# Manim Agent: Multi-Agent Math Animation System

Generate mathematical animations from natural language prompts using a LangGraph multi-agent pipeline, then add synchronized text-to-speech narration.

## What This Project Does

Input:
- A natural language request like: "Explain the chain rule visually"

Output:
- A rendered Manim video
- A generated narration script and TTS audio
- A final merged video with audio

## Architecture (Designed to Work in Practice)

This project uses a staged, retry-aware multi-agent architecture where each agent has a focused responsibility.

1. Math Understanding Agent
- Converts user intent into a strict scene plan with 3-6 beats.
- Produces objects, timing hints, narration beats, and retrieval hints.

2. Skill Loader Agent (LLM-based)
- Reads the scene plan.
- Enumerates available Manim skill files from the skill pack.
- Uses an LLM to select only relevant rules/templates/examples.
- Loads selected files into shared state for code generation.

3. Code Writer Agent
- Generates complete runnable Manim code using scene plan + loaded skills.
- On retries, rewrites code using prior stderr/error summaries.

4. Sandbox Executor Agent
- Runs Manim in a constrained subprocess.
- Captures stdout/stderr, resolves video output path.
- On failure, records retry context for the next code generation attempt.

5. TTS Narration Agent
- Generates spoken narration text aligned to animation duration.
- Synthesizes audio using Deepgram.

6. Assembler Agent
- Merges video and audio using ffmpeg.
- Handles duration mismatch via direct mux, tempo adjust, pad, or frame freeze.

## Pipeline Graph

START
→ math_understanding
→ skill_loader
→ code_writer
→ sandbox_executor
  - success → tts_narration → assembler → END
  - fail and retries remaining → increment_retry → code_writer
  - fail and retries exhausted → mark_failed → END

## Why This Architecture Works

- Separation of concerns: each agent is easier to prompt, test, and improve.
- Strong retrieval behavior: skill selection is context-aware and model-driven, not static keyword scoring.
- Retry memory loop: executor errors are fed back to code generation.
- Production-friendly graph: deterministic state transitions with clear terminal states.
- Extensible: you can add critic/evaluator agents later without rewriting the core flow.

## Current v1 Implementation Notes

Implemented in this repository:
- LLM-driven skill loader agent inserted as a dedicated graph node.
- Skill loading utilities refactored to file discovery + safe loading primitives.
- Code writer now requires preloaded skills from the skill loader stage.
- Config default for skills now points to repository-local skills path.
- Dependency ranges tightened to reduce major-version breakages.
- Added .env.example for configuration onboarding.

## Project Structure

- main.py: CLI and top-level pipeline execution
- core/graph.py: LangGraph wiring and retry routing
- core/state.py: shared Pydantic state models
- core/llm.py: task-to-provider model routing
- agents/: agent implementations
- skills_loader/: skill discovery/formatting utilities
- skills_loader/skills/: installed skill packs
- output/: generated media artifacts

## Prerequisites

1. Python 3.11+
2. ffmpeg installed and available on PATH
3. Manim dependencies available for your OS
4. At least one LLM provider key:
- Anthropic or OpenAI
5. Deepgram API key for TTS

### Ubuntu/Debian system packages

If uv/pip fails while building pycairo (for example: "Dependency 'cairo' not found"), install:

```bash
sudo apt update
sudo apt install -y pkg-config libcairo2-dev python3-dev ffmpeg
```

## Setup

### 1) Install dependencies

Using uv:

```bash
uv sync
```

Or with pip:

```bash
pip install -e .
```

### 2) Configure environment

Copy and edit environment file:

```bash
cp .env.example .env
```

Fill in:
- ANTHROPIC_API_KEY or OPENAI_API_KEY
- DEEPGRAM_API_KEY

Optional:
- ANTHROPIC_MODEL
- OPENAI_MODEL
- MANIM_QUALITY
- MAX_RETRIES

## Run

```bash
python main.py "Explain the Pythagorean theorem visually"
```

On success, final media is written under output/.

## FastAPI Service (Axion Integration)

Run the HTTP service:

```bash
uv run fastapi dev server.py
```

or:

```bash
uv run uvicorn server:app --reload --port 8010
```

Health:

```bash
curl http://localhost:8010/health
```

Create job:

```bash
curl -X POST http://localhost:8010/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "job_test_1",
    "prompt": "Explain binary search with a simple animated example",
    "webhook_url": "http://localhost:8000/internal/video-jobs/job_test_1/events",
    "webhook_secret": "dev-secret",
    "canvas_id": "canvas-test",
    "block_id": "block-test"
  }'
```

Response:

```json
{"job_id":"job_test_1","status":"accepted"}
```

The service runs generation in a background task, sends milestone webhooks, uploads
the final mp4 to Cloudinary, then sends a completed webhook with the Cloudinary URL.

## Configuration Reference

Environment variables:

- ANTHROPIC_API_KEY
- OPENAI_API_KEY
- ANTHROPIC_MODEL (default: claude-opus-4-5)
- OPENAI_MODEL (default: gpt-4o)
- DEEPGRAM_API_KEY
- MANIM_QUALITY (low_quality, medium_quality, high_quality)
- MANIM_OUTPUT_DIR (default: ./output)
- SKILLS_DIR (default: ./skills_loader/skills)
- SANDBOX_TIMEOUT (seconds)
- MAX_RETRIES
- MANIM_SERVICE_WEBHOOK_TIMEOUT (default: 10)
- CLOUDINARY_CLOUD_NAME
- CLOUDINARY_API_KEY
- CLOUDINARY_API_SECRET
- CLOUDINARY_FOLDER (default: axion/generated-videos)

## Error Handling Strategy

- If code fails in sandbox:
  - stderr summary is captured
  - failed code + error summary are appended to retry history
  - graph loops back to code_writer until MAX_RETRIES is reached
- If audio merge fails:
  - assembler falls back to exporting video without audio

## Suggested Near-Term v2 Upgrades

1. Add Evaluator Agent
- Scores visual clarity and mathematical correctness before final export.

2. Add Timing Alignment Agent
- Uses beat timestamps and speech pacing to better synchronize narration.

3. Add Retrieval Cache
- Cache skill selection results for similar plans to reduce token costs.

4. Add Test Harness
- Golden prompts + expected output checks for non-regression.

## License

Add your preferred license for the orchestration code in this repository.
