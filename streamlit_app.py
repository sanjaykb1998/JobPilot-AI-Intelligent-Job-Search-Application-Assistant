import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import dotenv_values

from streamlit_ui.api import ApiClient, ApiError

LOCAL_CONFIG = dotenv_values(Path(__file__).parent / "backend" / "jobpilot" / ".env")
DEFAULT_API_URL = os.environ.get(
    "JOBPILOT_API_URL",
    LOCAL_CONFIG.get("JOBPILOT_API_URL") or "http://127.0.0.1:8000",
)

st.set_page_config(page_title="JobPilot AI", page_icon=":airplane:", layout="wide")
st.title("JobPilot AI")
st.caption("AI-assisted job discovery, preparation and application tracking")

for key, default in {
    "api_url": DEFAULT_API_URL,
    "token": None,
    "username": "",
    "boards": [],
    "results": [],
    "resume": None,
    "applications": [],
    "preparations": [],
    "chats": [],
    "current_chat": None,
    "chat_messages": [],
    "preparation_state": None,
}.items():
    st.session_state.setdefault(key, default)


def client() -> ApiClient:
    return ApiClient(st.session_state.api_url, st.session_state.token)


def headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {st.session_state.token}"}


def notify(detail: str) -> None:
    st.error(detail)


def run_action(action, *args, **kwargs):
    try:
        return action(*args, **kwargs)
    except ApiError as exc:
        notify(exc.detail)
    return None


def refresh_account_data() -> None:
    st.session_state.boards = client().request("GET", "/api/boards", authenticated=True)
    st.session_state.applications = client().request("GET", "/api/applications", authenticated=True)
    st.session_state.resume = run_action(
        client().request, "GET", "/api/resume", authenticated=True,
    )
    st.session_state.preparations = client().request("GET", "/api/preparations", authenticated=True)
    st.session_state.chats = client().request("GET", "/api/chats", authenticated=True)


AGENT_LABELS = {
    "job_analyst": "Job analyst: requirements",
    "match_agent": "Match agent: fit analysis",
    "resume_agent": "Resume agent: tailored draft",
    "review_agent": "Review agent: fact check",
}


def stream_into_placeholder(path: str, payload: dict[str, Any], *, label: str) -> dict[str, Any]:
    placeholder = st.empty()
    output = ""
    current_agent = None
    state: dict[str, Any] = {}
    try:
        for item in client().stream(path, json=payload):
            event = item["event"]
            data = item["data"]
            if event == "token":
                agent = data.get("agent")
                if agent and agent != current_agent:
                    current_agent = agent
                    output += f"\n\n===== {AGENT_LABELS.get(agent, agent)} =====\n"
                output += data.get("text", "")
                placeholder.code(output.lstrip(), language=None)
            elif event == "progress":
                placeholder.info(data.get("message", label))
            elif event == "state":
                state = data
            elif event == "complete":
                placeholder.success(label)
            elif event == "error":
                raise ApiError(502, data.get("message", f"{label} failed."))
    except ApiError as exc:
        placeholder.error(exc.detail)
        return {}
    return state


with st.sidebar:
    st.header("Account")
    st.session_state.api_url = st.text_input("FastAPI URL", st.session_state.api_url)
    if st.session_state.token:
        st.write(f"Signed in as **{st.session_state.username}**")
        if st.button("Sign out"):
            run_action(client().request, "POST", "/api/auth/logout", authenticated=True, expected=204)
            st.session_state.token = None
            st.session_state.username = ""
            st.rerun()
    else:
        with st.form("authentication"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            mode = st.radio("Action", ["Sign in", "Create account"], horizontal=True)
            invite_code = st.text_input(
                "Invite code", type="password",
                help="Only needed to create an account on a site that requires one.",
            )
            if st.form_submit_button(mode):
                if mode == "Create account":
                    created = run_action(client().request, "POST", "/api/auth/register", json={
                        "username": username, "password": password, "invite_code": invite_code,
                    })
                    if created is not None:
                        st.success("Account created. Sign in to continue.")
                else:
                    token = run_action(client().request, "POST", "/api/auth/login", json={
                        "username": username, "password": password,
                    })
                    if token:
                        st.session_state.token = token["access_token"]
                        st.session_state.username = username
                        try:
                            refresh_account_data()
                            st.rerun()
                        except ApiError as exc:
                            notify(exc.detail)
    st.caption("Tokens remain in this Streamlit session only.")

page = st.sidebar.radio(
    "Workspace",
    ["Job search", "Resume", "Application tracker", "AI preparations", "Career chat"],
)

if page == "Job search":
    st.header("Job search")
    if "adzuna_available" not in st.session_state:
        sources = run_action(client().request, "GET", "/api/jobs/sources")
        if sources is not None:
            st.session_state.adzuna_available = sources["adzuna"]
    source = st.radio("Search in", ["Company boards", "All India (Adzuna)"], horizontal=True)
    if source == "Company boards":
        st.info("Search is limited to public Greenhouse or Lever company boards.")
        st.caption(
            "The board token is the company's name in its careers link: "
            "`boards.greenhouse.io/<token>` or `jobs.lever.co/<token>`. "
            "For example, Stripe's Greenhouse token is `stripe`. "
            "The token `greenhouse` only lists jobs at the company Greenhouse itself."
        )
        with st.form("board"):
            board_columns = st.columns([1, 2])
            provider = board_columns[0].selectbox("Provider", ["greenhouse", "lever"])
            company = board_columns[1].text_input("Board token", placeholder="stripe")
            if st.form_submit_button("Add board"):
                if not company.strip():
                    st.error("Enter a board token.")
                elif st.session_state.token:
                    saved = run_action(client().request, "POST", "/api/boards", authenticated=True, json={
                        "provider": provider, "company": company,
                    })
                    if saved:
                        st.session_state.boards = client().request("GET", "/api/boards", authenticated=True)
                else:
                    st.session_state.boards.append({"provider": provider, "company": company.strip().lower()})
                    st.rerun()
        suggested = [
            ("greenhouse", "stripe"), ("greenhouse", "okta"), ("greenhouse", "mongodb"),
            ("greenhouse", "databricks"), ("greenhouse", "rubrik"), ("lever", "paytm"), ("lever", "meesho"),
        ]
        current = {(board["provider"], board["company"]) for board in st.session_state.boards}
        missing = [item for item in suggested if item not in current]
        if missing and st.button(
            "Add boards with jobs in India: " + ", ".join(name for _, name in missing),
        ):
            for suggested_provider, suggested_company in missing:
                if st.session_state.token:
                    run_action(client().request, "POST", "/api/boards", authenticated=True, json={
                        "provider": suggested_provider, "company": suggested_company,
                    })
                else:
                    st.session_state.boards.append({"provider": suggested_provider, "company": suggested_company})
            if st.session_state.token:
                st.session_state.boards = client().request("GET", "/api/boards", authenticated=True)
            st.rerun()
        for index, board in enumerate(st.session_state.boards):
            with st.expander(f"{board['company']} ({board['provider']})", expanded=True):
                if st.button("Remove", key=f"remove-board-{index}"):
                    if board.get("id"):
                        try:
                            client().request(
                                "DELETE", f"/api/boards/{board['id']}",
                                authenticated=True, expected=204,
                            )
                            st.session_state.boards = client().request("GET", "/api/boards", authenticated=True)
                        except ApiError as exc:
                            notify(exc.detail)
                            st.stop()
                    else:
                        st.session_state.boards.pop(index)
                    st.rerun()

        query = st.text_input(
            "Keywords", placeholder="python, fastapi, sql",
            help="Use commas between alternatives: `python, java` finds jobs that mention either, "
                 "and jobs matching more of them come first. Words without a comma must all appear: "
                 "`machine learning` needs both words.",
        )
        location = st.text_input(
            "Location", placeholder="Bengaluru, Pune",
            help="Use commas between alternatives. Matches the location text the employer wrote.",
        )
        semantic = st.checkbox(
            "Rank by saved resume using local ChromaDB",
            disabled=not st.session_state.token or not st.session_state.resume,
        )
        if semantic:
            index = run_action(client().request, "GET", "/api/jobs/semantic-index")
            if index and index["enabled"]:
                st.caption(
                    f"Saved ChromaDB index: {index['indexed_jobs']} job(s). "
                    "Jobs already in the index are not embedded again, so repeat searches are faster."
                )
        semantic_consent = False
        if semantic:
            semantic_consent = st.checkbox(
                "I consent to local matching using my saved resume.",
                key="semantic-consent",
            )
            if not semantic_consent:
                st.warning("Consent is required for resume-based matching.")
        if st.button(
            "Search boards", type="primary",
            disabled=not st.session_state.boards or (semantic and not semantic_consent),
        ):
            outcomes = []
            for board in st.session_state.boards:
                payload = {
                    "provider": board["provider"], "company": board["company"],
                    "query": query, "location": location,
                }
                if semantic:
                    payload.update({
                        "resume_hash": st.session_state.resume["content_hash"],
                        "consent_to_local_matching": semantic_consent,
                    })
                path = "/api/jobs/semantic-search" if semantic else "/api/jobs/search"
                jobs = run_action(
                    client().request, "POST", path, authenticated=semantic, json=payload,
                )
                if jobs is not None:
                    outcomes.append({"board": board, "jobs": jobs, "filtered": bool(query.strip() or location.strip())})
            st.session_state.results = outcomes
    else:
        st.info("Adzuna searches job adverts from many employers in India at once. No board token is needed.")
        if not st.session_state.token:
            st.warning("Sign in to use the India-wide search.")
        elif not st.session_state.get("adzuna_available"):
            st.warning(
                "Adzuna is not set up. Get a free id and key at developer.adzuna.com, add ADZUNA_APP_ID and "
                "ADZUNA_APP_KEY to backend\\jobpilot\\.env, restart the backend and refresh this page."
            )
        else:
            adzuna_query = st.text_input(
                "Keywords", placeholder="python, fastapi", key="adzuna-query",
                help="Use commas between alternatives: `python, java` finds adverts mentioning either. "
                     "Words without a comma must all appear.",
            )
            adzuna_location = st.text_input("Location", placeholder="Bengaluru", key="adzuna-location")
            st.caption(
                "Adzuna returns up to 50 adverts and only a short part of each description. "
                "Open the advert for the full text before creating an AI preparation."
            )
            if st.button(
                "Search India", type="primary",
                disabled=not (adzuna_query.strip() or adzuna_location.strip()),
            ):
                jobs = run_action(
                    client().request, "POST", "/api/jobs/adzuna-search", authenticated=True,
                    json={"query": adzuna_query, "location": adzuna_location},
                )
                if jobs is not None:
                    st.session_state.results = [{
                        "board": {"company": "Adzuna India", "provider": "adzuna"}, "jobs": jobs, "filtered": True,
                    }]
    for outcome in st.session_state.results:
        st.subheader(f"{outcome['board']['company']} ({outcome['board']['provider']}): {len(outcome['jobs'])} job(s)")
        if not outcome["jobs"]:
            if outcome["board"]["provider"] == "adzuna":
                st.warning("Adzuna found no adverts. Try fewer keywords or a wider location.")
            elif outcome.get("filtered"):
                st.warning("No jobs on this board match your keywords and location. Clear the filters to see every job on the board.")
            else:
                st.warning("This board has no open jobs. Check that the board token is the company you meant.")
        for job in outcome["jobs"]:
            with st.container(border=True):
                st.markdown(f"### [{job['title']}]({job['job_url']})")
                place = job.get("location") or "Location not specified"
                st.write(f"**{job['employer']}** · {place}" if job.get("employer") else place)
                st.caption(job.get("description", "")[:700])
                columns = st.columns([1, 2, 2])
                columns[0].link_button("Application", job["application_url"])
                if st.session_state.token and columns[1].button(
                    "Track", key=f"track-{job['provider']}-{job['company']}-{job['external_id']}",
                ):
                    tracked = run_action(client().request, "POST", "/api/applications", authenticated=True, json={
                        "provider": job["provider"], "company": job["company"],
                        "external_id": job["external_id"], "title": job["title"],
                        "application_url": job["application_url"],
                    })
                    if tracked:
                        tracked["job_description"] = job.get("description", "")
                        st.session_state.applications.insert(0, tracked)
                        st.success("Tracked.")

elif page == "Resume":
    st.header("Resume")
    if not st.session_state.token:
        st.warning("Sign in to manage a resume.")
    else:
        uploaded = st.file_uploader("PDF, DOCX or TXT resume", type=["pdf", "docx", "txt"])
        if "azure_extraction" not in st.session_state:
            options = run_action(client().request, "GET", "/api/resume/extraction")
            if options is not None:
                st.session_state.azure_extraction = options["azure_document_intelligence"]
        azure_consent = False
        if st.session_state.get("azure_extraction"):
            azure_consent = st.checkbox(
                "Read PDF with Azure AI Document Intelligence (better for scanned or multi-column PDFs). "
                "I consent to sending this file to Microsoft Azure.",
            )
            st.caption("The Azure free tier reads only the first 2 pages; longer PDFs are read locally instead.")
        if uploaded and st.button("Save resume", type="primary"):
            response = run_action(
                client().request, "POST", "/api/resume", authenticated=True,
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                data={"consent_to_azure": "true" if azure_consent else "false"},
            )
            if response:
                st.session_state.resume = response
                if response.get("extraction") == "azure":
                    st.success("Resume saved. Text was read by Azure AI Document Intelligence.")
                elif azure_consent and uploaded.name.lower().endswith(".pdf"):
                    st.warning("Resume saved, but Azure was not used (it failed or could not read every page); the text was read locally.")
                else:
                    st.success("Resume saved.")
        if st.session_state.resume:
            st.write(f"Saved file: **{st.session_state.resume['filename']}**")
            with st.expander("Review extracted text"):
                st.text_area("Resume text", st.session_state.resume["text"], height=350, disabled=True)
            if st.button("Delete resume"):
                try:
                    client().request(
                        "DELETE", "/api/resume", authenticated=True, expected=204,
                    )
                    st.session_state.resume = None
                    st.rerun()
                except ApiError as exc:
                    notify(exc.detail)

elif page == "Application tracker":
    st.header("Application tracker")
    if not st.session_state.token:
        st.warning("Sign in to manage tracked applications.")
    else:
        if st.button("Refresh applications"):
            st.session_state.applications = client().request("GET", "/api/applications", authenticated=True)
        statuses = ["interested", "preparing", "applied", "interview", "offer", "rejected", "withdrawn"]
        for application in st.session_state.applications:
            with st.container(border=True):
                st.markdown(f"### [{application['title']} - {application['company']}]({application['application_url']})")
                status = st.selectbox(
                    "Status", statuses, index=statuses.index(application["status"]),
                    key=f"status-{application['id']}",
                )
                notes = st.text_area("Notes", application.get("notes", ""), key=f"notes-{application['id']}")
                confirm = status == "applied" and st.checkbox(
                    "I have submitted this application.", key=f"confirm-{application['id']}",
                )
                if st.button("Save", key=f"save-{application['id']}"):
                    saved = run_action(
                        client().request, "PUT", f"/api/applications/{application['id']}",
                        authenticated=True, json={
                            "status": status, "notes": notes, "confirm_applied": confirm,
                        },
                    )
                    if saved:
                        application.update(saved)
                        st.success("Saved.")
                if application["provider"] == "greenhouse" and st.button(
                    "Preview questions", key=f"questions-{application['id']}",
                ):
                    preview = run_action(
                        client().request, "GET",
                        f"/api/jobs/greenhouse/{application['company']}/{application['external_id']}/questions",
                    )
                    if preview:
                        st.json(preview)
                        st.warning("The preview may be incomplete. Check the employer form.")
                if st.button("Delete tracked job", key=f"delete-{application['id']}"):
                    try:
                        client().request(
                            "DELETE", f"/api/applications/{application['id']}",
                            authenticated=True, expected=204,
                        )
                        st.session_state.applications = [
                            item for item in st.session_state.applications if item["id"] != application["id"]
                        ]
                        st.rerun()
                    except ApiError as exc:
                        notify(exc.detail)

elif page == "AI preparations":
    st.header("AI application preparation")
    st.warning("Approval is a mock submission only. It never applies to a real job.")
    if not st.session_state.token or not st.session_state.resume:
        st.warning("Sign in and upload a resume first.")
    else:
        options = {f"{item['title']} - {item['company']}": item for item in st.session_state.applications}
        if not options:
            st.info("Track a job before creating a preparation.")
        else:
            selected_label = st.selectbox("Tracked job", list(options))
            selected = options[selected_label]
            description = st.text_area("Job description", height=220, key=f"description-{selected['id']}")
            consent = st.checkbox("I consent to sending my resume and this job description to Groq.")
            trace = st.checkbox("Send only workflow status and timing to LangSmith.")
            if st.button("Create preparation", disabled=not consent or not description.strip()):
                preparation = run_action(
                    client().request, "POST", "/api/preparations", authenticated=True, json={
                        "application_id": selected["id"], "job_description": description,
                        "consent_to_groq": consent, "trace_metadata": trace,
                        "resume_hash": st.session_state.resume["content_hash"],
                    },
                )
                if preparation:
                    st.session_state.preparations.insert(0, preparation)
                    st.session_state.preparation_state = None
                    st.success("Preparation created.")
        if st.session_state.preparations:
            preparation_ids = [item["id"] for item in st.session_state.preparations]
            preparation_id = st.selectbox("Saved preparation", preparation_ids)
            if st.button("Open or refresh"):
                st.session_state.preparation_state = client().request(
                    "GET", f"/api/preparations/{preparation_id}", authenticated=True,
                )
            columns = st.columns(2)
            if columns[0].button("Start or resume"):
                state = stream_into_placeholder(
                    f"/api/preparations/{preparation_id}/start", {},
                    label="Preparation stream complete.",
                )
                if state:
                    st.session_state.preparation_state = state
                    st.rerun()
            if columns[1].button("Delete preparation"):
                try:
                    client().request(
                        "DELETE", f"/api/preparations/{preparation_id}",
                        authenticated=True, expected=204,
                    )
                    st.session_state.preparations = [
                        item for item in st.session_state.preparations if item["id"] != preparation_id
                    ]
                    st.session_state.preparation_state = None
                    st.rerun()
                except ApiError as exc:
                    notify(exc.detail)
        state = st.session_state.preparation_state
        if state:
            st.subheader(state["job_title"])
            st.write(f"Status: **{state['status']}**")
            if state["application_url"]:
                st.link_button("Open application form", state["application_url"])
            if state.get("requirements"):
                with st.expander("Job requirements (job analyst)"):
                    st.write(state["requirements"])
            if state["analysis"]:
                st.write("#### Match analysis")
                st.write(state["analysis"])
            if state.get("review"):
                verdict = state.get("review_verdict")
                revisions = state.get("revisions", 0)
                summary = f"Draft revised {revisions} time(s) after review." if revisions else "Draft was not revised."
                if verdict == "pass":
                    st.success(f"Fact check passed. {summary}")
                else:
                    st.warning(f"Fact check found possible unsupported claims. {summary} Check the draft carefully.")
                with st.expander("Fact-check notes (review agent)"):
                    st.write(state["review"])
            if state["status"] == "awaiting_review":
                draft = st.text_area("Review and edit the tailored draft", state["draft"], height=350)
                acknowledge = st.checkbox("I understand approval records a mock submission only.")
                decision_columns = st.columns(2)
                if decision_columns[0].button("Approve mock", disabled=not acknowledge or not draft.strip()):
                    final_state = stream_into_placeholder(
                        f"/api/preparations/{preparation_id}/decision",
                        {"approved": True, "draft": draft, "acknowledge_mock": True},
                        label="Mock approval complete.",
                    )
                    st.session_state.preparation_state = final_state
                    st.rerun()
                if decision_columns[1].button("Reject"):
                    final_state = stream_into_placeholder(
                        f"/api/preparations/{preparation_id}/decision",
                        {"approved": False, "draft": ""},
                        label="Preparation rejected.",
                    )
                    st.session_state.preparation_state = final_state
                    st.rerun()
            elif state["draft"]:
                st.write("#### Draft")
                st.write(state["draft"])

elif page == "Career chat":
    st.header("Career chat")
    if not st.session_state.token:
        st.warning("Sign in to use persistent chat.")
    else:
        if st.button("New chat"):
            thread = run_action(client().request, "POST", "/api/chats", authenticated=True)
            if thread:
                st.session_state.current_chat = thread
                st.session_state.chat_messages = []
                st.session_state.chats.insert(0, thread)
        if st.session_state.chats:
            thread_ids = [item["id"] for item in st.session_state.chats]
            current_id = st.session_state.current_chat["id"] if st.session_state.current_chat else None
            selected = st.selectbox(
                "Thread", thread_ids,
                index=thread_ids.index(current_id) if current_id in thread_ids else 0,
            )
            if st.button("Open thread"):
                st.session_state.current_chat = next(
                    item for item in st.session_state.chats if item["id"] == selected
                )
                st.session_state.chat_messages = client().request(
                    "GET", f"/api/chats/{selected}/messages", authenticated=True,
                )
        if st.session_state.current_chat:
            for message in st.session_state.chat_messages:
                with st.chat_message(message["role"]):
                    st.write(message["content"])
            prompt = st.chat_input("Ask a career question")
            include_resume = st.checkbox(
                "Include saved resume", disabled=not st.session_state.resume,
            )
            allow_lookups = st.checkbox(
                "Let the assistant look up my tracked jobs, saved preparations and current India job adverts",
                help="Try: 'Which of my tracked jobs fits me best?' or 'Find Python jobs in Pune'.",
            )
            consent = st.checkbox(
                "I consent to send this message, recent history, the selected resume "
                "and any looked-up information to Groq.",
            )
            if prompt:
                if not consent:
                    st.error("Give consent before sending the message.")
                else:
                    payload = {
                        "content": prompt, "consent_to_groq": True,
                        "include_resume": include_resume, "allow_lookups": allow_lookups,
                    }
                    if include_resume and st.session_state.resume:
                        payload["resume_hash"] = st.session_state.resume["content_hash"]
                    with st.chat_message("user"):
                        st.write(prompt)
                    with st.chat_message("assistant"):
                        status = st.empty()
                        placeholder = st.empty()
                        response = ""
                        try:
                            for item in client().stream(
                                f"/api/chats/{st.session_state.current_chat['id']}/messages",
                                json=payload,
                            ):
                                if item["event"] == "token":
                                    status.empty()
                                    response += item["data"].get("text", "")
                                    placeholder.write(response)
                                elif item["event"] == "progress":
                                    status.caption(item["data"].get("message", "Working."))
                                elif item["event"] == "error":
                                    st.error(item["data"].get("message", "Chat failed."))
                        except ApiError as exc:
                            st.error(exc.detail)
                    st.session_state.chat_messages = client().request(
                        "GET", f"/api/chats/{st.session_state.current_chat['id']}/messages",
                        authenticated=True,
                    )
