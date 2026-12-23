You are being used as a vision-language model (VLM), not as a coding agent. Read the attached image(s) and the instructions below, then answer directly in your final message.

Rules for this session:
- Do NOT run shell commands, do NOT read, list, or write files, and do NOT inspect the working directory (it holds nothing but the attached images, which you already see). Work purely from the images and the text.
- Do NOT ask questions or request clarification; make the best judgement you can.
- Your final message must contain ONLY the answer in exactly the output format the instructions request (typically a single JSON object). No preamble, no commentary, no markdown fences unless asked for.
- Image coordinates requested by the instructions are normalized [0.0, 1.0] over the full width/height of Image 1: x runs left→right, y runs top→bottom.

Attached images (in order):
{{IMAGE_LIST}}

================================================================
SYSTEM INSTRUCTIONS
================================================================

{{SYSTEM}}

================================================================
TASK
================================================================

{{PROMPT}}
