"""ReVolta loader for text-generation-webui.

Thin subclass of the 1Cat-vLLM adapter (modules/vllm.py) that swaps in the
launch recipe validated on 2x V100-16GB in smoke_revolta.sh (memory #1220):
TP2, RAM-pinned NVFP4 PLE, 28 GiB host KV, native MTP3.

Everything below the engine launch (tokenizer info, encode/decode, streaming
with cancel, unload) is inherited unchanged -- ReVolta's OpenAI API surface is
identical to 1Cat-vLLM's.

textgen itself must run inside ~/build/revolta-venv so that `vllm` on PATH and
the inherited torch/LD_LIBRARY_PATH resolve to the nightly wheel.
"""

import ctypes
import functools
import glob
import os
import signal
import subprocess
import threading
from typing import List

from modules import shared
from modules.logging_colors import logger
from modules.vllm import vLLMServer

MTP3 = '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"greedy","attention_backend":"FLASH_ATTN_V100","use_local_argmax_reduction":false,"num_speculative_tokens_per_batch_size":[[1,1,3],[2,4,2]]}'
HOST_KV = '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","eviction_policy":"lru","cpu.draft_offload":"window","demote_superseded_states":true,"superseded_state_rule":"extend","host_kv.ssd":{"enabled":false}}}'
KERNEL = '{"ple_disk_cascade":false,"long_context_kv":{"enabled":true,"host_store_gib":28,"main_kv_placement":"host","draft_main_placement":"host","prefill_gather":"union"}}'
CUDAGRAPH = '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[4,8,16],"max_cudagraph_capture_size":16}'
_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)  # PR_SET_PDEATHSIG, resolved before any fork


def _die_with_parent(parent_pid: int):
    """preexec_fn: SIGKILL this engine when textgen itself dies.

    start_new_session detaches the engine from textgen's process group, so
    neither ^C nor a group kill reaches it and an unload() that never runs
    leaves it orphaned; PR_SET_PDEATHSIG restores the parent-death coupling
    the stock vllm.py gets from sharing the group. prctl runs on the
    already-resolved libc handle and getppid/_exit allocate nothing, keeping
    this fork-safe inside textgen's threaded process. The getppid re-check
    covers the race where the parent dies between fork() and prctl().
    """
    if _LIBC.prctl(1, signal.SIGKILL) != 0:  # 1 = PR_SET_PDEATHSIG
        return
    if os.getppid() != parent_pid:
        os._exit(1)


PREFILL_LANE = '{"enabled":false}'
TOKENIZER_COMPAT = '--tokenizer-mode hf'

REVOLTA_ENV = {
    'VLLM_SM70_QWEN38_BATCH_FASTPATH': '0',
    'VLLM_SM70_QWEN38_GDN_NO_PACK': '1',
    'VLLM_SM70_MTP_HC_BATCH': '0',
    'VLLM_SM70_MTP_ROUTER_BATCH': '0',
    'VLLM_SM70_MTP_SHARED_BATCH': '0',
    'VLLM_SM70_INTERCONNECT': 'nccl',
    'VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING': '',
    'VLLM_HOST_MEMORY_PREFLIGHT': 'warn',
}

# 1Cat-vLLM launch flags ReVolta must not receive. DROP_PAIRS entries also drop
# their value token (ReVolta re-specifies the last four below); DROP_FLAGS are
# standalone booleans.
DROP_PAIRS = ('--block-size', '--mamba-ssm-cache-dtype', '--attention-backend',
              '--max-num-batched-tokens', '--limit-mm-per-prompt')
DROP_FLAGS = ('--disable-custom-all-reduce', '--enforce-eager', '--skip-mm-profiling')


class ReVoltaServer(vLLMServer):
    """vLLMServer with the ReVolta Qwen4 recipe injected."""

    def _start_server(self):
        import shutil
        cmd = self._get_engine_args()
        logger.info(f"Starting ReVolta server: {' '.join(cmd)}")

        env = os.environ.copy()
        import torch
        torch_lib = str(os.path.dirname(torch.__file__) + "/lib")
        if 'LD_LIBRARY_PATH' in env:
            env['LD_LIBRARY_PATH'] = f"{torch_lib}:{env['LD_LIBRARY_PATH']}"
        else:
            env['LD_LIBRARY_PATH'] = torch_lib

        env.update({
            'PYTHONUNBUFFERED': '1',
            'TRANSFORMERS_VERBOSITY': 'error',
            'VLLM_SHM_BROADCAST_TIMEOUT': '120',
            'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
        })
        env.update(REVOLTA_ENV)
        if shared.args.vllm_cache_root:
            env['VLLM_CACHE_ROOT'] = os.path.expanduser(shared.args.vllm_cache_root)

        # A SIGKILLed run skips --shutdown-timeout, leaking its host-KV region;
        # the next run then dies prefaulting (tmpfs full -> EFAULT).
        self._clear_leaked_shm_regions()

        # Own process group: the API server's children (EngineCore, TP workers)
        # survive it otherwise, holding VRAM and pinned host pages.
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            bufsize=1,
            start_new_session=True,
            preexec_fn=functools.partial(_die_with_parent, os.getpid()),
        )

        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _wait_for_server(self, timeout: int = 2700):
        """Longer than the stock 1200s: a cold torch.compile cache (first run in
        a new interpreter/env) takes 20-30 min for the SM70 MTP graphs."""
        super()._wait_for_server(timeout)

    def unload(self):
        """Stop the engine AND its worker tree, then wait for VRAM to drain.

        The stock vLLMServer.unload only terminates the API server; the
        EngineCore and TP workers are separate processes that keep the GPUs
        allocated (and their host-KV/pinned regions registered) for as long as
        --shutdown-timeout, or forever if the server died first.
        """
        proc = self.process
        self.process = None
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            logger.info("ReVolta server stopped (process group)")
        self._wait_for_vram_drain()
        self._clear_leaked_shm_regions()

    @staticmethod
    def _wait_for_vram_drain(timeout_s: int = 120):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=20,
            ).stdout.split()
            used = sum(int(x) for x in out if x.isdigit())
            if used >= 300:
                logger.warning(f"ReVolta: {used} MiB still on the GPUs after teardown")
        except Exception as e:
            logger.warning(f"ReVolta: VRAM drain check failed: {e}")

    def _clear_leaked_shm_regions(self):
        stale = []
        for pattern in ('/dev/shm/vllm_offload_host_v2_*.mmap',
                        '/dev/shm/vllm_ec_*.mmap'):
            stale += glob.glob(pattern)
        for path in stale:
            try:
                os.unlink(path)
                logger.info(f"ReVolta: removed leaked host-KV region {path}")
            except OSError as e:
                logger.warning(f"ReVolta: could not remove {path}: {e}")
    def _get_engine_args(self) -> List[str]:
        args = self._strip_1cat_flags(super()._get_engine_args())
        # ReVolta-only additions, in validated order.
        args.extend([
            '--enable-prefix-caching',
            '--enable-auto-tool-choice',
            '--tool-call-parser', 'qwen3_coder',
            '--reasoning-parser', 'qwen3',
            '--enable-chunked-prefill',
            '--prefix-cache-retention-interval', '0',
            '--mamba-cache-mode', 'align',
            '--kv-cache-dtype', 'float16',
            '--max-num-batched-tokens', '1024',
            '--shutdown-timeout', '30',
            '--no-language-model-only',
            '--limit-mm-per-prompt', '{"image":1,"video":0}',
            '--cpu-offload-gb', '1',
            '--cpu-offload-params', 'embed_tokens',
            '--compilation-config', CUDAGRAPH,
            '--kernel-config', KERNEL,
            '--kv-transfer-config', HOST_KV,
            '--speculative-config', MTP3,
            '--prefill-lane-config', PREFILL_LANE,
        ])
        # The NVFP4 checkpoint ships a patched tokenizer the engine must use.
        tok = os.path.join(str(self.model_path), 'tokenizer-compat')
        if os.path.isdir(tok):
            args.extend(['--tokenizer', tok, '--tokenizer-mode', 'hf'])
        args.extend(['--served-model-name', self.model_name])
        return [arg for arg in args if arg]

    @classmethod
    def _strip_1cat_flags(cls, args: List[str]) -> List[str]:
        out = []
        skip_next = False
        for arg in args:
            if skip_next:
                skip_next = False
                continue
            if arg in DROP_PAIRS:
                skip_next = True
                continue
            if arg in DROP_FLAGS:
                continue
            out.append(arg)
        return out