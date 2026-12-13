# AgriSource Intelligence Assistant

Academic prototype for the IIM Kashipur AIDL project (Part B): district wheat yield-anomaly predictions from Part A plus a retrieval-augmented Gemini assistant over 16 public policy cards (PIB, ICAR, ITC public reports). Not an ITC system; no ITC internal data. Every answer needs analyst review.

Runs on Render's free web service (`render.yaml`). Set `GEMINI_API_KEY` in the Render dashboard. `MAX_CALLS_PER_DAY` caps Gemini calls (default 300).
