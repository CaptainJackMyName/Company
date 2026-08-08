# Company
Company for the lonely~

## Deployment
### Qwen3-TTS
```bash
CUDA_VISIBLE_DEVICES=1 vllm serve /data1/workspace/panfei/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
--served-model-name Qwen3-TTS-12Hz-1.7B-CustomVoice \
--gpu-memory-utilization 0.05 \
--omni --port 28091
```

## FAQ
1. Q: ImportError: libcudart.so.13: cannot open shared object file: No such file or directory
   A: export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH

## References
1. [Silero-VAD](https://github.com/snakers4/silero-vad)
2. [Whisper](https://github.com/openai/whisper)
3. [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)
4. [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
5. [speech-to-speech](https://github.com/huggingface/speech-to-speech)
6. [flet](https://github.com/flet-dev/flet)
7. [wan-streamer](https://wan-streamer.com/v0.3/)
