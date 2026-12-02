# SafeStay · Seattle · Group 5

Local Streamlit trip planner for reported incidents, hotel comparisons, attractions, and visit-month recommendations. Run all commands from this directory.

## Setup

Use Python 3.11 and JDK 17 or 11 for Spark. Set `JAVA_HOME` to the JDK you install. On macOS, `export JAVA_HOME=$(/usr/libexec/java_home -v 17)` selects JDK 17. The Streamlit app can read existing Parquet without starting Java.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

On Windows PowerShell use `py -3.11 -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` and `Copy-Item .env.example .env`. Set the JDK path using `$env:JAVA_HOME`. Start the app on the local machine for the demo. It has three views:

- **Assistant** asks for missing details, keeps the conversation, and answers from task facts.
  The configured model extracts the request. The task functions retrieve the matching Seattle data, including a specific month when requested. Interactive model calls use shorter timeouts and report rate limits without waiting through batch retries.
- **Map** limits check-in and checkout to the selected visit month and calculates nights from those dates. The month selects the matching historical Seattle incident averages for neighbourhood rankings. Hotel quotes use the exact future dates and guest count. Saved results appear immediately and the default search fills in missing quotes in the background. Unsuccessful live lookups are retried after a five-minute cooldown. Use **Hotels to check → 20** for the shorter demo and keep it at 50 for full searches. Choose **Request fresh hotel quotes** to refresh all quotes, or **Use saved quotes only** to replay without hotel API calls.
- **Seattle data** shows the historical outlook, best months, and recorded model comparison. Public data functions run independently of the chat model.

## Credentials

Set `GROQ_API_KEY` for the assistant and grounded summaries. For Task 3 use `GEMINI_API_KEY` plus a chosen free Flash model in `GEMINI_MODEL`, or run local Ollama and set `OLLAMA_MODEL`. Ollama defaults to `http://127.0.0.1:11434`. A free `SOCRATA_APP_TOKEN` reduces throttling. Xotelo and Overpass use no key. This machine already has Ollama’s `gemma3:4b` installed. You can select it for Task 3 with `OLLAMA_MODEL=gemma3:4b`. Set `OVERPASS_URL` only to select another working global Overpass instance.

If Groq is unavailable, use the course-permitted free OpenRouter fallback. Configure `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` and `SAFESTAY_MAIN_PROVIDER=openrouter` and pass `--main-provider openrouter` to Tasks 3 and 7. Record any substitution in the report. Values in the real process environment take precedence over `.env`. Keep keys out of messages, Git, and the archive.

## Generate the graded outputs

| Task | Command or entry point |
| --- | --- |
| 1 | `python -m safestay.incidents` |
| 2 and 6 | `python -m safestay.build --tasks incident` |
| 3 | `python -m safestay.task3 --input outputs/neighbourhood_month.parquet --second gemini` (or `--second ollama`) |
| 4 | `python -m safestay.build --tasks hotel` |
| 5 | `streamlit run app.py` and export the selected conversations via Task 7 |
| 7 | `python -m safestay.evaluate --transcripts` |
| 8 | `python -m safestay.build --tasks places` |

`python -m safestay.build` runs Tasks 2, 4, 6 and 8 together after Spark, sharing the first hotel search with Task 8. It uses July and October by default. Use `--no-llm` for key-free data runs. These runs produce tables and clearly labelled summary placeholders. Rerun with a model to generate grounded summaries. Use `--offline` to replay matching requests from disk. The evaluation fixture contains the 10 official Appendix B requests, 25 original requests, and 7 additional rehearsal turns. The rehearsal turns cover budgeting for a neighbourhood, asking for individual hotel rates as well as attractions, ambiguous months, past or far-future check-ins, and comparisons with unsupported cities.

The city incident dataset is `tazs-3rd5`. Spark applies the city polygon and writes one representative per report. Exact rules and cleaning counts are in `outputs/t1_summary.txt`. Incident rankings use historical report counts. Task 6 weights scaled temperature distance 70% and incidents 30%. Task 8’s formulas are documented in the generated report. Reported incident counts are not a measure of personal safety.

Use `python -m safestay.evaluate --cached-data --transcripts` to run the live model against saved travel data. The evaluation CSV labels the data mode and measures model calls, provider retries, and cache hits. Omit `--cached-data` to allow live travel API misses.

Hotel prices are specific to dates and occupancy and exclude separately charged fees. Results preserve live or cached status and retrieval date. The primary provider is Xotelo. The app replays matching saved quotes and can fill missing rates using Appendix A's SerpApi Google Hotels backup when a free `SERPAPI_API_KEY` is configured. A saved Overpass response is preferred for Seattle attractions. If Overpass is down, the project can read a cached Seattle OpenStreetMap extract, with the extract source shown on the map. To regenerate that fallback from the public BBBike Seattle PBF, install `osmium==4.2.0` and run `python -m safestay.osm_extract Seattle.osm.pbf`. Public service calls are spaced per service within each process. Avoid running two live requests to the same provider from separate processes at once.

The chat shows recommendations and matching saved quotes first. With complete stay details, **Check hotel prices** fills in missing quotes in the background. Both the chat and map show 10 hotels at a time by default, with a control to show the full search list. For a sightseeing stay, the shortlist is ordered by how many recommended places are within 1 km of each hotel. The price comparison list is ordered by lowest available nightly rate.

## Report and one-ZIP submission

Keep actual member contributions and an AI-use disclosure in separate text files. Include who used each tool, affected parts, and how team members checked or changed the work. Save the full unedited course development chats in `ai_transcripts/<Member>-<Tool>-<Number>.pdf`. Task 5’s app conversations belong in `outputs/t5_transcripts.md`.

```bash
python -m safestay.submission --draft
python -m safestay.submission --contributions path/to/contributions.txt --disclosure path/to/disclosure.txt
```

The draft archive is visibly labelled and carries its missing-items list. The final executable check writes `submission/Group05-Seattle-GP2.zip` when required outputs exist. It includes the source, README, safe cache entries or the supplied cache link, outputs, report, and transcript PDFs. It excludes actual keys, raw incident Parquet and the cache pages reconstructing that raw dataset. Ask the instructor how to share those raw pages if required by the cache rule. For a shareable cache of 200 MB or more, write the instructor-accessible link in `submission/cache-link.txt`.

Confirm the live demo slot length with the TA because the written handout and lecture differ. Rehearse from a fresh extract of the submitted version. Show the architecture, then TA-selected monthly outlook, live hotel search and replay, nearby options, best months and a model comparison, and the attraction map. Have all three members ready for the unseen requests and code questions.
