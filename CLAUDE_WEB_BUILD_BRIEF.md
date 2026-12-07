# Claude Build Brief: CODE9 Web Application

Repository: `dariuscade1102-crypto/Tiny9`
Working branch: `claude/code9-web-interface`
Base branch: `main`

## Mission

Build a real, mobile-first web interface for CODE9 that can connect to the existing TINY9/CODE9 C++ model. This repository currently documents a C++17 command-line Transformer project. The README identifies the project as TINY9 v0.4 and the CMake project version is 0.4.0. Do not assume that a web server, REST API, streaming API, browser runtime, or Android app already exists.

The owner may separately provide a newer V0.6 ZIP. If provided, inspect that exact archive too and treat it as the current implementation source for any differences. Do not silently mix incompatible versions. Report discrepancies between the GitHub repository and supplied archive before integrating them.

## Non-negotiable rules

1. Inspect the complete source tree, README, CMake configuration, model API, tokenizer, checkpoint format, generation path, and tests before designing integration.
2. Preserve the existing C++ model, training behavior, checkpoint compatibility, CPU path, and optional CUDA path. Do not rewrite the Transformer in JavaScript or replace it with a hosted/pretrained model.
3. Never fabricate responses. The UI must show a clear unavailable/error state if the model service is not running.
4. Do not claim CUDA, GPU, streaming, offline, or mobile inference works unless it is implemented and tested.
5. Do not commit secrets, API keys, checkpoints, datasets, build output, or personal files.
6. Keep changes on this branch. Do not push directly to `main`, force-push, or delete existing project files.
7. Work incrementally. Compile and run tests after backend changes. If a feature cannot be completed safely, document the blocker rather than faking it.

## Hardware and development constraints

The developer's Windows laptop is modest: Intel Core i5-8300H, NVIDIA GTX 1050 2 GB VRAM, and 8 GB system RAM. Keep the service lightweight:
- CPU-only operation must remain available.
- CUDA must be optional, never required to launch the web app.
- Avoid large dependencies and unnecessary background processes.
- Bound request sizes, prompt length, concurrency, and memory use.
- Do not load duplicate model copies per browser session.
- Make model path and service settings configurable.

## Product scope

Create a polished CODE9 interface that works on:
- Android phones and tablets in modern browsers
- Desktop browsers
- Narrow and wide screens

Use a maintainable TypeScript frontend. React + Vite is acceptable if it fits the project. Keep the UI dependency footprint reasonable.

### Main chat

Implement:
- New conversation
- Conversation list and local history
- Rename and delete conversations
- Message composer and send action
- Stop generation when the backend supports cancellation
- Regenerate response only when supported
- Markdown rendering with safe HTML handling
- Syntax-highlighted code blocks with language labels
- Copy code and copy response
- Clear loading, empty, offline, and error states
- Accessible keyboard and touch interactions

Do not store chat history remotely by default. Explain where local history is stored and provide a clear-history action.

### Modes

Provide General, Coding, and Defensive Cybersecurity modes. A mode must affect a real backend prompt/configuration path. Do not merely change a decorative label.

Cybersecurity features are limited to defensive and authorized work: secure code review, vulnerability explanation, remediation, configuration/log review, and safe testing advice. Do not add malware generation, credential theft, stealth, persistence, or unauthorized access features.

### Settings

Only expose controls supported by the actual model/API. Potential settings include temperature, token limit, top-k, top-p, repeat penalty, model/checkpoint selection, and backend URL. Inspect the current implementation first. Unsupported controls must be omitted or clearly disabled with an explanation.

## Backend integration

The current repository documents a CLI (`tiny9 train`, `tiny9 generate`, `tiny9 info`) and a C++ core. It does not document an HTTP server. Inspect the actual model API before choosing an approach.

Preferred approach:
- Add a small local C++ HTTP service or a minimal adapter that calls the existing C++ inference library directly.
- Keep inference in the C++ engine.
- Do not shell-concatenate user input into commands.
- Do not expose arbitrary filesystem paths or arbitrary command execution.
- Bind to loopback by default (127.0.0.1), unless an explicit secure configuration is provided.
- Restrict CORS to the configured frontend origin.
- Validate JSON, content type, prompt size, generation parameters, and request rate.
- Do not expose the local service to the public internet by default.
- If browser access from another device on a LAN is supported, require explicit opt-in and explain the security implications.

Possible API shape (adapt to the actual engine; these are proposals, not existing endpoints):
- `GET /api/health`: service and model readiness
- `GET /api/model`: model metadata, tokenizer and capabilities
- `POST /api/chat`: one request/response generation
- `POST /api/chat/stream`: streaming only if token generation can be exposed reliably
- `GET /api/settings` and `POST /api/settings`: only for implemented settings

If streaming requires a significant rewrite of generation, first ship a correct non-streaming API and document streaming as a later milestone. Never simulate token streaming by splitting a completed response and claiming true streaming.

## Mobile-first UX

- Responsive navigation drawer/sidebar
- Composer remains usable when the mobile keyboard opens
- No horizontal page overflow
- Code blocks scroll horizontally within their own container
- Touch targets are comfortable
- Conversation list works on narrow screens
- Respect reduced-motion preferences
- Keep rendering efficient for long conversations
- Include tablet and desktop layouts
- Provide light/dark themes if it does not delay core functionality

## Privacy and security

- Local-first chat history.
- No analytics or telemetry by default.
- No source-code upload to third parties.
- Never embed secrets in frontend bundles.
- Safe Markdown rendering; sanitize or disable raw HTML.
- Validate all server inputs and outputs.
- Protect against path traversal, command injection, oversized payloads, and unsafe origins.
- Do not allow arbitrary shell execution or arbitrary file reads through the API.
- Add a clear service status and explain whether inference is local or remote.

## Suggested project layout

Adapt to the repository rather than forcing this exact layout:

```text
web/
  package.json
  index.html
  src/
    app/
    components/
    features/chat/
    features/settings/
    lib/api/
    styles/
  tests/
service/
  include/
  src/
  tests/
docs/
  WEB_APP.md
```

Do not place web dependencies inside the C++ core unless necessary. Keep CMake build options for the service optional so existing CLI builds remain unchanged.

## Testing and acceptance criteria

At minimum:
1. Existing C++ configure/build succeeds with the default CPU configuration.
2. Existing CTest suite passes.
3. Optional CUDA configuration remains optional and does not break CPU builds.
4. Service health endpoint reports accurate model readiness.
5. A real prompt reaches the actual C++ model and returns its actual output.
6. Invalid requests are rejected safely.
7. No fake assistant output is used when the backend is unavailable.
8. Frontend builds cleanly and has tests for API errors and core chat behavior.
9. Verify layouts at approximately 360px, 390px, 768px, and desktop widths.
10. Document any tests that could not be run and why.

Record exact commands and actual outcomes. Do not claim tests passed unless you ran them.

## Deliverables

- Complete web frontend source
- Minimal backend service/adapter, if implemented
- API contract documentation
- Setup and run instructions for Windows
- Android browser testing instructions
- Environment example with placeholders only
- Automated tests
- Updated README section linking to the web-app documentation
- A concise implementation report with completed, incomplete, and unverified items

## Execution order

1. Audit repository and any separately supplied V0.6 archive.
2. Write a short architecture note and identify integration risks.
3. Implement a minimal real inference service without changing model semantics.
4. Build the responsive chat UI against that service.
5. Add defensive validation, local history, settings, and error states.
6. Run existing C++ tests, service tests, frontend tests, and production build.
7. Update docs and report limitations.

Do not stop at a screenshot, static mockup, or plan. Deliver a working application. If blocked by missing model APIs or archive differences, explain precisely what is missing and request the smallest required input.
