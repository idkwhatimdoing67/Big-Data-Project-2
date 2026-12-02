"""SafeStay's Seattle chat and map, served locally by Streamlit."""

import json
import os
from calendar import month_name, monthrange
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from safestay.assistant import Assistant, Conversation, today_in_seattle
from safestay.http import HttpCache, ROOT, ServiceError
from safestay.llm import LanguageModel
from safestay.map_updates import start_chat_quote_update, start_map_update
from safestay.tasks import Results, Section, TeamTasks
from safestay.travel import QUOTE_HORIZON_DAYS, nearby_options, quote_sources

HOTEL_COLOR = "#00665C"
ATTRACTION_COLOR = "#9E4727"

st.set_page_config(page_title="SafeStay · Seattle", layout="wide")

st.html("""
<style>
    [data-testid="stMainBlockContainer"] {
        max-width: 72rem;
        padding-top: 4.5rem;
        padding-inline: clamp(1rem, 4vw, 3rem);
    }
    .st-key-app_heading h1 {
        font-size: clamp(2.3rem, 5vw, 3.25rem);
        line-height: 1.06;
        letter-spacing: -0.035em;
        padding-block: 0;
    }
    .st-key-app_heading [data-testid="stCaptionContainer"] {
        font-size: 1rem;
        color: #455E55;
        margin-top: 0.35rem;
    }
    [data-testid="stMainBlockContainer"] [data-testid="stDivider"] hr {
        margin-block: 0.5rem;
    }
    [data-testid="stBottomBlockContainer"] {
        max-width: 72rem;
        padding-inline: clamp(1rem, 4vw, 3rem);
    }
    [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] p {
        max-width: 72ch;
    }
    [data-testid="stCaptionContainer"] a { text-underline-offset: 0.18em; }
</style>
""")

TABLE_COLUMNS = {
    "rank": "Rank", "month": "Month", "hotel": "Hotel", "attraction": "Place",
    "neighbourhood": "Neighbourhood", "type": "Type", "score": st.column_config.NumberColumn("Score", format="%.3f"),
    "average_temperature_f": st.column_config.NumberColumn("Avg. temperature (°F)", format="%.2f"),
    "distance_from_70_f": st.column_config.NumberColumn("Distance from 70°F", format="%.2f"),
    "average_reported_incidents": st.column_config.NumberColumn("Avg. reported incidents", format="%.2f"),
    "nightly_usd": st.column_config.NumberColumn("Nightly price (USD)", format="$%.2f"),
    "stay_total_usd": st.column_config.NumberColumn("Stay total (USD)", format="$%.2f"),
    "nearby_nightly_usd": st.column_config.NumberColumn("Nearby nightly price (USD)", format="$%.2f"),
    "median_nightly_usd": st.column_config.NumberColumn("Median nightly price (USD)", format="$%.2f"),
    "city_share_percent": "Share of city reports (%)", "seasonal_ratio": "Seasonal ratio",
    "average_persons": "Avg. reports against persons", "average_property": "Avg. property reports",
    "average_other": "Avg. other reports", "booking_site_rates": "Booking site rates",
    "cheapest_site": "Cheapest site", "booking_site": "Booking site", "quote_status": "Quote status",
    "retrieved_at": "Retrieved (UTC)", "quote_retrieved_at": "Quote retrieved (UTC)",
    "cached_quote_age": "Cached quote age", "distance_km": "Distance (km)",
    "cheapest_nearby_hotel": "Cheapest nearby hotel", "hotels_within_1_km": "Hotels within 1 km",
    "attraction_count": "Places to visit", "budget_hotels": "Hotels within budget",
    "recommended_places_within_1_km": "Recommended places within 1 km",
}


def provider():
    return os.getenv("SAFESTAY_MAIN_PROVIDER") or "groq"


def source_label(source):
    parts = [source.name]
    if source.detail:
        parts.append(source.detail)
    if source.retrieved_at:
        stamp = datetime.fromisoformat(source.retrieved_at.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        timestamp = stamp.astimezone(timezone.utc).strftime("%b %d, %Y %H:%M UTC")
        if source.cached is not None:
            parts.append("Cached quote" if source.cached else "Live quote")
        parts.append(f"Retrieved {timestamp}")
        if source.cached:
            parts.append(quote_age(stamp))
    return " · ".join(parts)


def quote_age(stamp):
    minutes = max(0, int((datetime.now(timezone.utc) - stamp).total_seconds() // 60))
    if minutes >= 1440:
        return f"{minutes // 1440} days old"
    if minutes >= 60:
        return f"{minutes // 60} hours old"
    return f"{minutes} min old" if minutes else "less than a minute old"


def render_sections(sections, *, key="results"):
    for index, section in enumerate(sections):
        st.markdown(f"#### {section.title}")
        if section.message:
            st.info(section.message)
        if section.rows:
            visible = section.rows
            if section.title in {"Hotel rates by booking site", "Hotels near recommended places"} and len(visible) > 10:
                if not st.toggle(f"Show all {len(visible)} hotels", key=f"{key}-all-{index}"):
                    order = ("most recommended places within 1 km first" if section.title == "Hotels near recommended places"
                             else "lowest available nightly prices first")
                    st.caption(f"Showing 10 of {len(visible)} hotels, {order}.")
                    visible = visible[:10]
            rows = []
            for row in visible:
                month = str(row.get("month", ""))
                if month.isdecimal() and 1 <= int(month) <= 12:
                    row = {**row, "month": month_name[int(month)]}
                stamp = row.get("retrieved_at") or row.get("quote_retrieved_at")
                if stamp and str(row.get("quote_status", "")).startswith("cached"):
                    row = {**row, "cached_quote_age": quote_age(datetime.fromisoformat(stamp))}
                rows.append(row)
            st.dataframe(rows, hide_index=True, width="stretch", column_config=TABLE_COLUMNS)
        for source in section.sources:
            detail = source_label(source)
            if source.url and source.url.startswith("https://") and detail.startswith(source.name):
                detail = f"[{source.name}]({source.url}){detail[len(source.name):]}"
            st.caption(detail)


def reset_chat():
    st.session_state.conversation = Conversation()
    st.session_state.messages = []
    st.session_state.chat_quotes = {}


@st.fragment(run_every="1s")
def chat_quote_progress(turn):
    future = st.session_state.chat_quotes[turn]
    if not future.done():
        st.caption("Checking hotel prices in the background.")
        return
    try:
        st.session_state.chat_quotes[turn] = future.result()
    except (ServiceError, OSError, ValueError) as error:
        st.session_state.chat_quotes[turn] = str(error)
    st.rerun()


def render_chat_quotes(turn, reply):
    if not reply.quote_tasks:
        return
    quote = st.session_state.chat_quotes.get(turn)
    if isinstance(quote, str):
        st.info(quote)
    elif isinstance(quote, Results):
        st.markdown("#### Hotel quote check results")
        render_sections(quote.sections, key=f"chat-live-{turn}")
        return
    elif quote is not None:
        chat_quote_progress(turn)
        return
    if st.button("Check hotel prices", key=f"chat-search-{turn}"):
        try:
            st.session_state.chat_quotes[turn] = start_chat_quote_update(reply.fields, reply.quote_tasks)
        except ServiceError as error:
            st.session_state.chat_quotes[turn] = str(error)
        st.rerun()


def chat_page():
    if "conversation" not in st.session_state:
        reset_chat()
    st.session_state.setdefault("chat_quotes", {})
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader("Trip assistant", anchor=False)
        if st.session_state.messages:
            st.button("New conversation", on_click=reset_chat, icon=":material/add:")
    if not st.session_state.messages:
        st.markdown("Compare hotels, find places to visit, or see how weather and reported incidents vary by month.")
    for turn, (role, message) in enumerate(st.session_state.messages):
        with st.chat_message(role, avatar=":material/person:" if role == "user" else ":material/explore:"):
            if role == "user":
                st.write(message)
            else:
                st.write(message.text)
                render_sections(message.results.sections, key=f"chat-{turn}")
                render_chat_quotes(turn, message)
    composer = st if st.session_state.messages else st.container()
    request = composer.chat_input("Ask about planning a trip to Seattle", max_chars=3000)
    if request:
        http = HttpCache()
        with st.spinner("Checking your request…"):
            try:
                assistant = Assistant(LanguageModel(http, provider(), interactive=True),
                                      TeamTasks(http), defer_quotes=True)
                answer = assistant.reply(request, st.session_state.conversation)
            except (ValueError, ServiceError) as error:
                st.error(str(error))
                return
        st.session_state.messages.extend([("user", request), ("assistant", answer)])
        st.rerun()


@st.fragment(run_every="1s")
def map_update_status():
    future = st.session_state.map_job
    if not future.done():
        st.caption("Checking live hotel quotes in the background. Available saved quotes are shown below.")
        return
    del st.session_state.map_job
    try:
        trip, _ = st.session_state.map_result
        st.session_state.map_result = (trip, future.result())
        st.session_state.map_notice = "Live quote check finished. Each result shows its quote status."
    except (ServiceError, OSError, ValueError) as error:
        st.session_state.map_notice = f"The live quote check could not finish. {error}"
    st.rerun()


def map_page():
    st.subheader("Seattle map", anchor=False)
    st.markdown("Compare hotel quotes and places to visit for your Seattle stay.")
    today = today_in_seattle()
    earliest = today + timedelta(days=1)
    latest = today + timedelta(days=QUOTE_HORIZON_DAYS)
    months = {}
    visit_month = earliest.replace(day=1)
    while visit_month < latest:
        days = monthrange(visit_month.year, visit_month.month)[1]
        first = max(visit_month, earliest)
        last = min(visit_month.replace(day=days), latest)
        if first < last:
            months[visit_month] = (first, last)
        visit_month += timedelta(days=days)
    default_month = next((month for month in months if month.month == 7), next(iter(months)))

    with st.container(border=True):
        left, right = st.columns(2)
        visit_month = left.selectbox("Visit month", tuple(months), index=list(months).index(default_month),
                                     format_func=lambda value: value.strftime("%B %Y"), key="map_month")
        budget = right.number_input("Nightly budget (USD)", min_value=1, value=180, step=5)
        first, last = months[visit_month]
        latest_check_in = last - timedelta(days=1)
        default_check_in = min(max(visit_month.replace(day=15), first), latest_check_in)
        left, right = st.columns(2)
        check_in = left.date_input("Check-in date", value=default_check_in, min_value=first,
                                   max_value=latest_check_in, key=f"map_check_in_{visit_month}")
        checkout_after = check_in or default_check_in
        check_out = right.date_input("Checkout date", value=min(checkout_after + timedelta(days=3), last),
                                     min_value=checkout_after + timedelta(days=1), max_value=last,
                                     key=f"map_checkout_{check_in}", disabled=check_in is None)
        valid_dates = bool(check_in and check_out and first <= check_in < check_out <= last)
        left, right = st.columns(2, vertical_alignment="bottom")
        guests = left.number_input("Guests", min_value=1, value=2)
        if valid_dates:
            nights = (check_out - check_in).days
            right.caption(f"{nights} {'night' if nights == 1 else 'nights'} · Both dates stay within {visit_month:%B %Y}.")
        else:
            right.caption(f"Choose both dates within {visit_month:%B %Y}.")
        with st.expander("Hotel quote settings"):
            quote_mode = st.selectbox("Hotel quotes", ("Use saved quotes when available",
                                                       "Request fresh hotel quotes",
                                                       "Use saved quotes only"))
            hotel_limit = st.selectbox("Hotels to check", (50, 20))
        run = st.button("Show hotels and places", type="primary", disabled=not valid_dates)
        st.caption("Neighbourhood rankings use Seattle reports from 2022–2024 for the selected calendar month. "
                   "Hotel quotes use your exact stay dates and guest count.")
    if run:
        if not valid_dates:
            st.warning("Choose a checkout after check-in within the selected month.")
            return
        trip = {"city": "Seattle", "month": visit_month.month, "check_in": check_in.isoformat(),
                "max_price_per_night": budget, "nights": nights, "guests": guests,
                "refresh_quotes": quote_mode == "Request fresh hotel quotes", "hotel_limit": hotel_limit}
        try:
            result = TeamTasks(HttpCache(offline=True)).map(dict(trip, saved_quotes_only=True))
        except (ServiceError, OSError) as error:
            st.info(str(error))
            return
        st.session_state.pop("map_job", None)
        st.session_state.pop("map_notice", None)
        st.session_state.map_result = (trip, result)
        missing = (not result.hotel_points or
                   any(row["quote_status"] == "unavailable" for row in result.hotel_points) or
                   not result.attraction_points)
        if quote_mode != "Use saved quotes only" and (trip["refresh_quotes"] or missing):
            try:
                st.session_state.map_job = start_map_update(trip)
            except ServiceError as error:
                st.session_state.map_notice = str(error)

    if "map_result" not in st.session_state:
        return
    trip, result = st.session_state.map_result
    st.subheader("Search results", anchor=False)
    check_in = datetime.fromisoformat(trip["check_in"]).date()
    check_out = check_in + timedelta(days=trip["nights"])
    st.caption(f"{check_in:%b %d, %Y} to {check_out:%b %d, %Y} · {trip['nights']} "
               f"{'night' if trip['nights'] == 1 else 'nights'} · "
               f"{trip['guests']} guests · up to ${trip['max_price_per_night']:,} per night")
    if "map_job" in st.session_state:
        map_update_status()
    elif "map_notice" in st.session_state:
        st.caption(st.session_state.map_notice)
    points = [
        {"lat": point["lat"], "lon": point["lon"], "marker_color": color}
        for group, color in ((result.hotel_points, HOTEL_COLOR),
                             (result.attraction_points, ATTRACTION_COLOR))
        for point in group
    ]
    if points:
        st.markdown('<span style="color:#00665C">●</span> Hotels &nbsp;&nbsp; '
                    '<span style="color:#9E4727">●</span> Places to visit', unsafe_allow_html=True)
        st.map(pd.DataFrame(points), latitude="lat", longitude="lon", color="marker_color",
               size=85, height=470)
    else:
        st.info("No map markers were returned for this search.")
    st.caption("Attraction data and map attribution · © OpenStreetMap contributors")
    if result.hotel_points:
        by_name = {row["hotel"]: row for row in result.hotel_points if "hotel_id" in row}
        if by_name:
            selected = st.selectbox("Find alternatives within 2 km", sorted(by_name),
                                    index=None, key=f"nearby-{check_in}-{check_out}-{trip['guests']}")
            if selected in by_name:
                options = nearby_options(result.hotel_points, by_name[selected])
                render_sections([Section(f"Alternatives near {selected}", options,
                                         quote_sources(result.hotel_points, trip),
                                         None if options else "No other fetched hotel was within 2 km.")])
    render_sections(result.sections)


def data_page():
    st.subheader("Seattle data", anchor=False)
    month = st.selectbox("Reported incidents by month", range(1, 13), width=300,
                         index=today_in_seattle().month - 1, format_func=lambda value: month_name[value])
    backend = TeamTasks(HttpCache())
    for task in ("outlook", "best_months"):
        try:
            trip = {"city": "Seattle", "month": month} if task == "outlook" else {"city": "Seattle"}
            render_sections(backend.run(task, trip).sections)
        except (ServiceError, OSError) as error:
            st.info(str(error))
    st.subheader("Model estimates compared with reported data")
    comparison = ROOT / "outputs/t3_llm_answers.json"
    if not comparison.is_file():
        st.info("The Task 3 comparison is available after both models have been run.")
        return
    recorded = json.loads(comparison.read_text(encoding="utf-8"))
    rows = [{"Provider": row["provider"], "Model": row["model"], "Condition": row["condition"],
             "Spearman": row["metrics"].get("spearman"), "Top-five overlap": row["metrics"].get("top_5_overlap"),
             "Median percentage error": row["metrics"].get("median_percentage_error"),
             "Provider status": row["service_error"]} for row in recorded["runs"]]
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Spearman": st.column_config.NumberColumn("Spearman", format="%.3f"),
        "Median percentage error": st.column_config.NumberColumn("Median error (%)", format="%.2f"),
    })
    st.caption("Sources · Task 3 LLM estimates compared with Task 1 Seattle SPD report averages.")


with st.container(key="app_heading", gap=None):
    st.title("SafeStay", anchor=False)
    st.caption("Seattle trip planner")
page = st.segmented_control("Page", ("Assistant", "Map", "Seattle data"),
                            default="Assistant", key="page", label_visibility="collapsed") or "Assistant"
st.divider()
if page == "Assistant":
    chat_page()
elif page == "Map":
    map_page()
else:
    data_page()
