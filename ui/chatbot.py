"""Floating bottom-right Gemini AI Chatbot persisted to SQLite."""

from __future__ import annotations

import uuid

import streamlit as st

from services.database import (
    clear_chat_history,
    load_chat_history,
    save_chat_message,
)
from services.gemini_assistant import ask_stockscope_assistant, is_gemini_configured

_WELCOME_MESSAGE = (
    "Hi! I'm **StockScope AI**. Ask me anything about the selected stock, "
    "charts, **Random Forest vs LSTM**, how the **hybrid forecast** was calculated, "
    "risk insights, **BUY / HOLD / SELL** recommendations, or your portfolio."
)


def _get_session_id() -> str:
    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = uuid.uuid4().hex[:16]
    return str(st.session_state["chat_session_id"])


def _build_combined_context() -> dict:
    context = dict(st.session_state.get("terminal_context") or {})
    context["active_page"] = st.session_state.get("active_step_label", "Home")
    if "portfolio_context" in st.session_state:
        context["portfolio"] = st.session_state["portfolio_context"]
    try:
        from services.fundamentals import get_all_cached_fundamentals

        funds = get_all_cached_fundamentals()
        if funds:
            context["all_fundamentals"] = funds
            active_sym = (context.get("active_stock") or {}).get("symbol")
            if active_sym and active_sym in funds:
                context["active_fundamentals"] = funds[active_sym]
    except Exception:
        pass
    return context


def _submit_chat_question(question: str) -> None:
    session_id = _get_session_id()
    context = _build_combined_context()
    active_symbol = (context.get("active_stock") or {}).get("symbol")
    active_page = str(context.get("active_page") or "")

    history: list[dict[str, str]] = list(st.session_state.get("chatbot_messages") or [])
    history.append({"role": "user", "content": question})
    try:
        save_chat_message(session_id, "user", question, active_symbol=active_symbol, active_page=active_page)
    except Exception:
        pass

    typing_slot = st.empty()
    typing_slot.markdown(
        '<div class="ss-typing-row">'
        '<span class="ss-typing-dots"><span></span><span></span><span></span></span>'
        '<span>StockScope AI is thinking…</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    try:
        reply = ask_stockscope_assistant(
            question=question,
            history=history[:-1],
            context=context,
        )
    finally:
        typing_slot.empty()
    history.append({"role": "assistant", "content": reply.text})
    st.session_state["chatbot_messages"] = history
    st.session_state["chatbot_last_mode"] = reply.mode
    st.session_state["chatbot_last_note"] = reply.note
    try:
        save_chat_message(
            session_id,
            "assistant",
            reply.text,
            mode=reply.mode,
            active_symbol=active_symbol,
            active_page=active_page,
        )
    except Exception:
        pass


_PUBLIC_WELCOME = (
    "Hi! I'm **StockScope AI**. Ask me about **Reliance, TCS, Infosys, or Bajaj Finance**, "
    "what **revenue vs. net profit** means, or how **Random Forest and LSTM** work together!"
)
_PUBLIC_CHAT_LIMIT = 5
_PUBLIC_MAX_CHARS = 400
_PUBLIC_RESTRICTED_KEYWORDS = (
    "my portfolio",
    "my holding",
    "my watchlist",
    "my budget",
    "my account",
    "saved chat",
    "admin",
    "where should i invest",
    "should i buy",
    "should i sell",
)


def _submit_public_chat_question(question: str) -> None:
    cleaned = question.strip()
    if not cleaned:
        return
    if len(cleaned) > _PUBLIC_MAX_CHARS:
        st.warning(f"Please keep demo questions under {_PUBLIC_MAX_CHARS} characters.")
        return
    if int(st.session_state.get("public_chat_count", 0)) >= _PUBLIC_CHAT_LIMIT:
        st.session_state["public_chat_restricted"] = True
        return
    lowered = cleaned.lower()
    if any(k in lowered for k in _PUBLIC_RESTRICTED_KEYWORDS):
        st.session_state["public_chat_restricted"] = True
        st.session_state["public_chat_messages"].append({"role": "user", "content": cleaned})
        st.session_state["public_chat_messages"].append(
            {
                "role": "assistant",
                "content": "Sign in to unlock personalized AI insights and the complete StockScope experience.",
            }
        )
        return

    from ui.public_home import _build_public_context

    st.session_state["public_chat_restricted"] = False
    history: list[dict[str, str]] = list(st.session_state.get("public_chat_messages") or [])
    history.append({"role": "user", "content": cleaned})
    typing_slot = st.empty()
    typing_slot.markdown(
        '<div class="ss-typing-row">'
        '<span class="ss-typing-dots"><span></span><span></span><span></span></span>'
        '<span>StockScope AI is thinking…</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    try:
        reply = ask_stockscope_assistant(
            question=cleaned,
            history=history[:-1],
            context=_build_public_context(),
        )
    finally:
        typing_slot.empty()
    history.append({"role": "assistant", "content": reply.text})
    st.session_state["public_chat_messages"] = history
    st.session_state["public_chat_count"] = int(st.session_state.get("public_chat_count", 0)) + 1
    st.session_state["chatbot_last_mode"] = reply.mode
    st.session_state["chatbot_last_note"] = reply.note


def render_floating_chatbot(public_mode: bool = False) -> None:
    """Render the persistent bottom-right floating AI assistant button and drawer."""
    session_id = _get_session_id()
    if "chat_open" not in st.session_state:
        st.session_state["chat_open"] = False
    if public_mode:
        st.session_state.setdefault("public_chat_count", 0)
        st.session_state.setdefault("public_chat_restricted", False)
        if "public_chat_messages" not in st.session_state:
            st.session_state["public_chat_messages"] = [{"role": "assistant", "content": _PUBLIC_WELCOME}]
        messages = st.session_state["public_chat_messages"]
    else:
        if "chatbot_messages" not in st.session_state:
            try:
                saved = load_chat_history(session_id, limit=40)
            except Exception:
                saved = []
            if saved:
                st.session_state["chatbot_messages"] = [
                    {"role": m["role"], "content": m["content"]} for m in saved
                ]
            else:
                st.session_state["chatbot_messages"] = [{"role": "assistant", "content": _WELCOME_MESSAGE}]
        messages = st.session_state["chatbot_messages"]

    if st.session_state["chat_open"]:
        with st.container(key="stockscope_chat_drawer"):
            gemini_ready = is_gemini_configured()
            mode_badge = (
                '<span class="ss-badge ss-badge-green" style="white-space:nowrap;">Gemini Live</span>'
                if gemini_ready
                else '<span class="ss-badge ss-badge-muted" style="white-space:nowrap;">Local Mode</span>'
            )
            hdr_left, hdr_clear, hdr_close = st.columns([2.4, 0.75, 0.55], vertical_alignment="center")
            with hdr_left:
                st.markdown(
                    f"""
                    <div style="display:flex; align-items:center; gap:0.45rem; white-space:nowrap;">
                      <span style="display:inline-grid; width:20px; height:20px; place-items:center; border-radius:50%; background:rgba(16,185,129,0.16); color:#34D399; font-size:0.75rem; box-shadow:0 0 12px rgba(16,185,129,0.5);">✦</span>
                      <strong style="color:#F8FAFC; font-size:0.93rem;">StockScope AI</strong>
                      {mode_badge}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with hdr_clear:
                if st.button("Clear", key="chat_clear_btn", type="secondary", width="stretch"):
                    if public_mode:
                        st.session_state["public_chat_messages"] = [{"role": "assistant", "content": _PUBLIC_WELCOME}]
                        st.session_state["public_chat_restricted"] = False
                    else:
                        st.session_state["chatbot_messages"] = [{"role": "assistant", "content": _WELCOME_MESSAGE}]
                        try:
                            clear_chat_history(session_id)
                        except Exception:
                            pass
                    st.session_state["chatbot_last_note"] = ""
                    st.rerun()
            with hdr_close:
                if st.button("✕", key="chat_close_btn", type="secondary", width="stretch"):
                    st.session_state["chat_open"] = False
                    st.rerun()

            if public_mode:
                remaining = max(0, _PUBLIC_CHAT_LIMIT - int(st.session_state.get("public_chat_count", 0)))
                st.caption(f"Public AI Preview · {remaining}/{_PUBLIC_CHAT_LIMIT} free questions left")
            elif st.session_state.get("chatbot_last_note"):
                st.caption(str(st.session_state["chatbot_last_note"]))

            with st.container(height=230, border=False):
                for msg in messages:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            if public_mode and (
                st.session_state.get("public_chat_restricted")
                or int(st.session_state.get("public_chat_count", 0)) >= _PUBLIC_CHAT_LIMIT
            ):
                st.info("Sign in to unlock personalized AI insights and the complete StockScope experience.")

            q1, q2, q3 = st.columns(3, gap="small")
            quick_prompts = (
                [
                    ("Rev vs Profit", "Explain the difference between revenue and net profit."),
                    ("RF & LSTM?", "How do Random Forest and LSTM work in StockScope?"),
                    ("TCS vs Infosys", "Compare TCS and Infosys."),
                ]
                if public_mode
                else [
                    ("Health?", "Is this company profitable and financially healthy?"),
                    ("Compare", "Compare TCS, Infosys, and Reliance."),
                    ("Invest ₹10k", "I have ₹10,000. Where should I compare investing?"),
                ]
            )
            for col, (label, prompt_text) in zip((q1, q2, q3), quick_prompts):
                with col:
                    if st.button(label, key=f"chat_quick_{label}", type="secondary", width="stretch"):
                        if public_mode:
                            _submit_public_chat_question(prompt_text)
                        else:
                            _submit_chat_question(prompt_text)
                        st.rerun()

            with st.form("floating_chat_form", clear_on_submit=True):
                inp_col, send_col = st.columns([3.2, 1.0], vertical_alignment="center")
                with inp_col:
                    user_prompt = st.text_input(
                        "Ask StockScope AI",
                        placeholder="Ask about price, forecast, MAE, or risk...",
                        label_visibility="collapsed",
                        key="floating_chat_input",
                    )
                with send_col:
                    submitted = st.form_submit_button("Send", type="primary", width="stretch")

                if submitted and user_prompt.strip():
                    if public_mode:
                        _submit_public_chat_question(user_prompt.strip())
                    else:
                        _submit_chat_question(user_prompt.strip())
                    st.rerun()

    with st.container(key="stockscope_chat_fab"):
        fab_label = "✕ Close AI" if st.session_state["chat_open"] else "✦ StockScope AI"
        if st.button(fab_label, key="stockscope_chat_toggle_btn", type="primary"):
            st.session_state["chat_open"] = not st.session_state["chat_open"]
            st.rerun()
