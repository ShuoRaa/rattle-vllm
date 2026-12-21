# rattle-vllm

An independent, experimental LLM inference engine written in [Rattle](https://github.com/anthropics/rattle). The goal is to rebuild the serving stack from first principles, starting with a reproducible CPU baseline. This project is unaffiliated with vLLM and Anthropic.

## Scope

| Layer | Goal |
| --- | --- |
| V1 | Manage KV memory with bounded allocation and reuse |
| V2 | Reuse exact token prefixes across generation requests |
| V3 | Schedule prefill and decode work across active sequences |
| V4 | Load weights and execute model layers directly in Rattle |
| V5 | Validate generation against reference models, eventually including Qwen4 |
| V6 | Serve requests through an OpenAI-compatible API |

This is early work. GPU execution, Qwen4 and production compatibility are future goals. See [LICENSE](LICENSE) for Apache-2.0 terms.
