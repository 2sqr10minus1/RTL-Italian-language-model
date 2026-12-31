# TinyGPT-IT: A Transformer-Based Language Model Implemented in Verilog

**Estimated peak hardware throughput: ~16,800 tokens/s at 500 MHz, theoretically achieving approximately 60× the throughput of the software model (~280 tokens/s).**

*Note: Hardware throughput is a theoretical estimate derived from the current RTL execution-cycle model under a short-context condition (L = 1), not a measured silicon result. The software baseline is approximately 280 tokens/s.*

**An experimental Tiny LPU architecture for autoregressive language model inference.**

The project explores the implementation of a tiny Transformer language model as a dedicated hardware inference engine using Verilog RTL.

The original Italian language model was first trained and tested in software. Its inference throughput was approximately **280 tokens/s** in the regular software implementation. The next step was to translate its core Transformer inference architecture into synthesizable-style Verilog RTL, exploring how a small language model could operate as an independent Language Processing Unit (LPU), rather than relying on a conventional CPU or GPU execution pipeline.
<p align="center">
  <img
    src="https://github.com/user-attachments/assets/767e699d-4fdf-4708-b91e-a05874f23ed4"
    width="600"
    alt="TinyGPT-IT RTL Architecture"
  />
</p>
The project is intended as an architectural exploration of dedicated Transformer inference hardware.

## 1. Project Origin

This project started with a simple question:

**Can a tiny language model be transformed into a standalone hardware inference engine?**

Instead of designing a general-purpose processor, the project focuses on implementing the essential operations required for autoregressive Transformer inference:

- Token and positional embedding
- Layer normalization
- Multi-head self-attention
- Key-Value (KV) caching
- Feed-forward networks
- GELU activation
- Language model output projection
- Autoregressive token generation

## Model Overview

TinyGPT-IT Stories is a compact, character-level Italian language model based on a causal Transformer decoder architecture.

The model was developed as an experimental platform for exploring the mapping of autoregressive language-model inference onto dedicated digital hardware using Verilog RTL.

Unlike conventional language models that use subword tokenization (such as BPE), TinyGPT-IT operates directly on individual characters. Each character is treated as one token.

### Model Specifications

| Property | Configuration |
|---|---|
| Model Name | TinyGPT-IT Stories |
| Model Type | Character-level Transformer Decoder |
| Language | Italian |
| Task | Autoregressive Text Generation |
| Total Parameters | 538,923 (~539K) |
| Vocabulary Size | 43 |
| Transformer Layers | 2 |
| Hidden Dimension | 128 |
| Attention Heads | 4 |
| Head Dimension | 32 |
| FFN Hidden Dimension | 512 |
| Maximum Context Length | 1024 characters |
| Positional Encoding | Learned |
| Output Head | Linear, untied |
| Attention Mechanism | Causal Self-Attention |
| Inference Strategy | Autoregressive Generation |

### Training Configuration

The model was trained on a deliberately small dataset consisting of 10 Italian short stories.

The training objective was to investigate whether a compact Transformer could memorize and autoregressively reproduce complete stories from their initial words.

| Property | Value |
|---|---:|
| Training Stories | 10 |
| Total Training Characters | 5,384 |
| Batch Size | 5 |
| Maximum Epochs | 3,000 |
| Optimizer | AdamW |
| Learning Rate | 0.002 |
| Target Training Loss | 0.01 |

The training process uses an early-stopping condition based on achieving correct character predictions across all training stories.

### Hardware Implementation

The trained model's inference architecture was translated into Verilog RTL.

The hardware implementation uses INT16 weights and INT32 activations, with a 16-lane multiply-accumulate datapath and a KV cache for autoregressive attention.

The project focuses on exploring the hardware execution of a compact Transformer rather than building a general-purpose language model.

*Note: Since this is a character-level model, throughput measurements are expressed in character-level tokens per second. They should not be directly interpreted as conventional BPE-token throughput.*

The resulting design is a dedicated Transformer inference architecture written in Verilog.

## 2. Hardware Architecture

| Component | Configuration |
|---|---|
| Transformer layers | 2 |
| Hidden dimension | 128 |
| Attention heads | 4 |
| Head dimension | 32 |
| Feed-forward dimension | 512 |
| MAC parallelism | 16 lanes |
| Weight precision | INT16 |
| Activation precision | INT32 |
| Inference mode | Autoregressive decoding |
| KV Cache | On-chip memory architecture |

The architecture uses a shared 16-lane multiply-accumulate (MAC) datapath for major matrix-vector operations, including QKV projection, attention output projection, feed-forward layers, and the language model head.

A finite-state machine (FSM) coordinates the inference process, while dedicated memory structures maintain model parameters, intermediate activations, and KV Cache data.

## 3. Hardware Design Concept

The design adopts a dedicated inference architecture rather than a conventional general-purpose CPU.

Its main characteristics include:

- Shared MAC execution resources to reduce duplicated arithmetic hardware.
- Dedicated attention computation and KV Cache management.
- Fixed-point arithmetic for hardware-oriented inference.
- FSM-based execution control.
- A memory-centric architecture designed around Transformer inference workloads.

The current RTL is an architectural prototype. Its memory arrays and timing behavior still require technology-specific implementation before physical fabrication.

## 4. ASIC Estimation and Embedded MCU Comparison

For an initial ASIC feasibility estimate, the project uses a mature CMOS process comparable to the process generation associated with the STM32H7 family.

The STM32H743 is selected as a reference embedded processor because it represents a high-performance microcontroller with a Cortex-M7 core.

| Parameter | STM32H743 | TinyGPT-IT LPU (Estimated) |
|---|---:|---:|
| Process reference | 40 nm class | 40 nm CMOS assumption |
| CPU / Core frequency | Up to 480 MHz | 500 MHz target |
| Processing architecture | ARM Cortex-M7 | Dedicated Transformer engine |
| Compute structure | General-purpose CPU + DSP | 16-lane MAC |
| On-chip SRAM | Up to 1 MB | Approximately 2.26 MiB explicit data storage |
| Embedded Flash | Up to 2 MB | Model ROM / weight storage, implementation-dependent |
| Main workload | General embedded computing | Transformer inference |

The STM32H7 family also includes related devices such as STM32H723, H725, H747 and H7A3, covering different frequency, memory and single-/dual-core configurations.

The LPU is not intended to replace the general-purpose capabilities of an STM32 MCU. Instead, it investigates whether a specialized architecture can execute a narrowly defined Transformer workload more efficiently.

### Preliminary ASIC Estimates

| Parameter | Estimated Value |
|---|---:|
| Process | 40 nm CMOS |
| Target frequency | 500 MHz |
| Core voltage assumption | 1.1 V |
| Die area | 4.3–7.5 mm² |
| Typical power estimate | Approximately 250 mW |
| Theoretical MAC throughput | 8 GMAC/s |
| Equivalent arithmetic throughput | 16 GOPS |

These values are preliminary architectural estimates, not results from synthesis, place-and-route, or silicon measurements. Actual area, timing and power will depend on the memory macros, standard-cell library, physical implementation and switching activity.

## 5. Context Length vs. Token Generation Speed

Autoregressive Transformer inference becomes increasingly expensive as the context grows because each new token must attend to the previous tokens stored in the KV Cache.

For the current RTL architecture, the estimated token execution cycle count is:

$$
C_{\mathrm{token}} = 29754 + 32L
$$

where \(L\) represents the current context length in tokens.

Assuming a 500 MHz clock:

$$
\mathrm{TPS} = \frac{500,000,000}{29754 + 32L}
$$

The following results are theoretical estimates based on the current FSM schedule and ideal memory access assumptions.

| Context Length | Estimated Cycles / Token | Estimated Latency | Estimated Throughput |
|---:|---:|---:|---:|
| 1 | 29,786 | 59.57 μs | 16,786 tokens/s |
| 32 | 30,778 | 61.56 μs | 16,245 tokens/s |
| 64 | 31,802 | 63.60 μs | 15,723 tokens/s |
| 128 | 33,850 | 67.70 μs | 14,771 tokens/s |
| 256 | 37,946 | 75.89 μs | 13,177 tokens/s |
| 512 | 46,138 | 92.28 μs | 10,832 tokens/s |
| 1024 | 62,522 | 125.04 μs | 7,997 tokens/s |

### Throughput Comparison

The regular software implementation of the Italian language model achieved approximately **280 tokens/s**.

Under the idealized 500 MHz hardware model, the estimated LPU throughput ranges from approximately **8,000 to 16,800 tokens/s**, depending on context length.

This suggests a potential throughput improvement of approximately 29× to 60× over the reported software baseline.

**Important:** This is a comparison between a software measurement and a theoretical hardware estimate, not a measured hardware speedup. The two results are not yet benchmarked under identical execution conditions.

### Why Does Context Length Matter?

The attention mechanism scans the historical Key-Value data for every generated token.

As a result:

- Short contexts provide higher generation throughput.
- Longer contexts require more attention computation.
- KV Cache access becomes increasingly important.
- Generation speed gradually decreases as the context grows.

This behavior is an important consideration when designing a dedicated Transformer inference processor.

## 6. Project Status and Future Direction

The current project focuses on establishing a complete RTL-level Transformer inference architecture and estimating its potential ASIC characteristics.

Future work may include:

1. Improving MAC utilization and arithmetic parallelism.
2. Optimizing attention normalization and KV Cache access.
3. Exploring memory-centric and compute-in-memory architectures.
4. Investigating emerging non-volatile memory technologies for future LPU implementations.
5. Evaluating area, power, latency and energy efficiency under realistic ASIC implementation assumptions.

The long-term goal is to explore a dedicated, energy-efficient LPU architecture for small language model inference.

---

**Project Type:** Experimental AI Accelerator / LPU  
**HDL:** Verilog  
**Model:** Tiny Italian Language Model  
**Target Application:** Autoregressive Transformer Inference  
**ASIC Reference:** 40 nm CMOS, STM32H7-class process generation  
**Status:** RTL Prototype and Preliminary ASIC Estimation

