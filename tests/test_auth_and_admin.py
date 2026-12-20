"""Tests for role-based auth, SQLite admin/monitoring helpers, and Admin Dashboard RBAC."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from services.auth import (
    authenticate_user,
    bootstrap_admin_from_env,
    hash_password,
    is_admin_user,
    register_user,
    require_admin,
    verify_password,
)
from services.database import (
    get_database_stats,
    get_recommendation_counts,
    get_stock_data_status,
    get_system_logs,
    init_database,
    list_users,
    log_system_event,
    set_user_active,
    update_user_role,
    upsert_company,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class AuthAndDatabaseAdminTests(unittest.TestCase):
    def test_scrypt_hash_and_verify(self) -> None:
        h1 = hash_password("StrongPass!123")
        h2 = hash_password("StrongPass!123")
        self.assertTrue(h1.startswith("scrypt$"))
        self.assertNotEqual(h1, h2)  # unique random salt
        self.assertTrue(verify_password("StrongPass!123", h1))
        self.assertFalse(verify_password("WrongPass!123", h1))

    def test_registration_bootstrap_and_rbac_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "auth_test.db"
            init_database(db)

            # Without env vars or secrets, bootstrap creates no default admin.
            with patch("services.auth._read_bootstrap_admin_credentials", return_value=(None, None)):
                self.assertFalse(bootstrap_admin_from_env(db))

            # Env-var bootstrap creates initial admin securely.
            with patch.dict(
                os.environ,
                {
                    "STOCKSCOPE_ADMIN_USERNAME": "bossadmin",
                    "STOCKSCOPE_ADMIN_PASSWORD": "EnvAdminPassword#99",
                },
            ):
                self.assertTrue(bootstrap_admin_from_env(db))
                self.assertFalse(bootstrap_admin_from_env(db))  # idempotent

            # Self-registration ALWAYS produces role='user'.
            reg_user = register_user("alice", "AlicePass#123", email="alice@example.com", db_path=db)
            self.assertEqual(reg_user["role"], "user")
            self.assertFalse(is_admin_user(None))
            self.assertFalse(is_admin_user(reg_user))
            with self.assertRaises(PermissionError):
                require_admin(reg_user)

            # Authenticate regular user by USERNAME and by EMAIL, plus admin.
            alice = authenticate_user("alice", "AlicePass#123", db_path=db)
            alice_by_email = authenticate_user("alice@example.com", "AlicePass#123", db_path=db)
            boss = authenticate_user("bossadmin", "EnvAdminPassword#99", db_path=db)
            self.assertIsNotNone(alice)
            self.assertIsNotNone(alice_by_email)
            self.assertEqual(alice["id"], alice_by_email["id"])
            self.assertIsNotNone(boss)
            self.assertTrue(is_admin_user(boss))
            require_admin(boss)  # does not raise

            # Password hashes must never appear in list_users().
            listed = list_users(db)
            self.assertEqual(len(listed), 2)
            self.assertTrue(all("password_hash" not in u for u in listed))

            # Disabled user cannot authenticate.
            set_user_active(int(alice["id"]), False, db_path=db)
            self.assertIsNone(authenticate_user("alice", "AlicePass#123", db_path=db))

            # Promote/demote works.
            update_user_role(int(alice["id"]), "admin", db_path=db)
            set_user_active(int(alice["id"]), True, db_path=db)
            alice_re = authenticate_user("alice", "AlicePass#123", db_path=db)
            self.assertTrue(is_admin_user(alice_re))

    def test_db_stats_company_upsert_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ops_test.db"
            init_database(db)

            upsert_company("HDFCBANK.NS", "HDFC Bank", "Banking", description="Private sector bank", db_path=db)
            status = get_stock_data_status(db)
            self.assertTrue(any(r["symbol"] == "HDFCBANK.NS" for r in status))

            log_system_event("ERROR", "yfinance", "Sample network timeout", db_path=db)
            log_system_event("INFO", "auth", "Sample info event", db_path=db)
            self.assertEqual(len(get_system_logs(level="ERROR", db_path=db)), 1)
            self.assertEqual(len(get_system_logs(level=None, db_path=db)), 2)

            stats = get_database_stats(db)
            self.assertTrue(stats["connected"])
            self.assertEqual(stats["engine"], "SQLite")
            self.assertEqual(stats["table_counts"]["companies"], 5)
            self.assertEqual(get_recommendation_counts(db), {"BUY": 0, "HOLD": 0, "SELL": 0})


class AdminDashboardUITests(unittest.TestCase):
    def test_navigation_order_and_rbac_in_apptest(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=90)
        at.run()
        self.assertFalse(at.exception)

        # Unauthenticated visitor lands on public homepage with Sign In / Get Started, AI Assistant, and floating chatbot.
        pub_keys = {b.key for b in at.button}
        self.assertIn("pub_explore_further", pub_keys)
        self.assertIn("pub_ai_assistant_btn", pub_keys)
        self.assertIn("hdr_signin_btn", pub_keys)
        self.assertIn("hdr_signup_btn", pub_keys)
        self.assertIn("stockscope_chat_toggle_btn", pub_keys)
        self.assertNotIn("pub_chat_toggle_btn", pub_keys)
        self.assertNotIn("pub_nav_home", pub_keys)

        # Clicking Explore Further redirects unauthenticated visitor to Sign In / Sign Up.
        at.button(key="pub_explore_further").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["active_step"], "auth")
        self.assertEqual(at.session_state["post_login_redirect"], "select")

        # Direct state/URL access to protected portfolio & admin redirects to auth when logged out.
        at.session_state["active_step"] = "portfolio"
        at.run()
        self.assertEqual(at.session_state["active_step"], "auth")
        self.assertEqual(at.session_state["post_login_redirect"], "portfolio")

        at.session_state["active_step"] = "admin"
        at.run()
        self.assertEqual(at.session_state["active_step"], "auth")

        # Authenticated regular user sees full navigation + chatbot, but NO Admin button.
        at.session_state["current_user"] = {
            "id": 100,
            "username": "alice_user",
            "role": "user",
            "is_active": True,
        }
        at.session_state["active_step"] = "home"
        at.run()
        self.assertFalse(at.exception)

        nav_buttons = [b.label for b in at.button if (b.key or "").startswith("step_nav_")]
        self.assertEqual(
            nav_buttons,
            [
                "Home",
                "Explore Stocks",
                "My Portfolio",
                "Stock Analysis",
                "AI Insights",
                "Recommendations",
                "Profile",
            ],
        )
        self.assertIn("stockscope_chat_toggle_btn", {b.key for b in at.button})
        self.assertNotIn("hdr_admin_btn", {b.key for b in at.button})
        self.assertNotIn("hdr_mode_btn", {b.key for b in at.button})

        # Regular user attempting Admin route is blocked.
        at.session_state["active_step"] = "admin"
        at.run()
        self.assertTrue(any("Access denied" in e.value for e in at.error))

        # Active admin user sees Admin button and renders Admin Dashboard cleanly.
        at.session_state["current_user"] = {
            "id": 999,
            "username": "admin_test",
            "role": "admin",
            "is_active": True,
        }
        at.session_state["active_step"] = "admin"
        at.run()
        self.assertFalse(at.exception)
        self.assertIn("hdr_admin_btn", {b.key for b in at.button})
        self.assertFalse(any("Access denied" in e.value for e in at.error))

    def test_signin_form_redirects_and_hides_login_for_user_and_admin(self) -> None:
        from unittest.mock import patch

        at = AppTest.from_file(APP_PATH, default_timeout=90)
        at.run()
        at.button(key="hdr_signin_btn").click().run()
        self.assertEqual(at.session_state["active_step"], "auth")
        self.assertIn("auth_in_identifier", {t.key for t in at.text_input})

        # 1. Regular user signs in via form -> immediately redirected to dashboard, login form gone
        fake_user = {"id": 42, "username": "reg_login_user", "email": "reg@example.com", "role": "user", "is_active": True}
        with patch("ui.auth_page.authenticate_user", return_value=fake_user):
            at.text_input(key="auth_in_identifier").input("reg@example.com")
            at.text_input(key="auth_in_password").input("Pass#1234")
            next(b for b in at.button if b.label == "Sign In →").click().run()

        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["current_user"]["username"], "reg_login_user")
        self.assertEqual(at.session_state["active_step"], "home")
        self.assertNotIn("auth_in_identifier", {t.key for t in at.text_input})
        self.assertIn("step_nav_home", {b.key for b in at.button})

        # Trying to visit auth while already signed in keeps user on dashboard without login form
        at.session_state["active_step"] = "auth"
        at.run()
        self.assertEqual(at.session_state["active_step"], "home")
        self.assertNotIn("auth_in_identifier", {t.key for t in at.text_input})

        # Logout clears session & returns to public homepage
        at.button(key="hdr_logout_btn").click().run()
        self.assertIsNone(at.session_state["current_user"])
        self.assertEqual(at.session_state["active_step"], "home")
        self.assertIn("pub_explore_further", {b.key for b in at.button})

        # 2. Admin user signs in via form -> redirected to dashboard with Admin button, login form gone
        at.button(key="hdr_signin_btn").click().run()
        fake_admin = {"id": 1, "username": "admin_login_user", "email": "admin@example.com", "role": "admin", "is_active": True}
        with patch("ui.auth_page.authenticate_user", return_value=fake_admin):
            at.text_input(key="auth_in_identifier").input("admin_login_user")
            at.text_input(key="auth_in_password").input("AdminPass#1234")
            next(b for b in at.button if b.label == "Sign In →").click().run()

        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["current_user"]["role"], "admin")
        self.assertEqual(at.session_state["active_step"], "home")
        self.assertNotIn("auth_in_identifier", {t.key for t in at.text_input})
        self.assertIn("hdr_admin_btn", {b.key for b in at.button})


if __name__ == "__main__":
    unittest.main()
