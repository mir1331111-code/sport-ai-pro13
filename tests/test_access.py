import secrets
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ui import access


class AccessTests(unittest.TestCase):
    def screen(self):
        return AppTest.from_string("""
from ui.access import login
import streamlit as st
if login():
    st.button("Private")
else:
    st.caption("Guest")
""").run(timeout=15)

    def test_fail_closed(self):
        for password in ("", "short", " " * 24, "ВАШ_ЛИЧНЫЙ_ПАРОЛЬ"):
            with patch.dict("os.environ", {access.SETTING: password}):
                app = self.screen()
                self.assertFalse(app.exception)
                self.assertFalse(app.button)
                self.assertFalse(app.text_input)
                self.assertFalse(app.file_uploader)

    def test_session_isolated_and_revoked(self):
        password = secrets.token_urlsafe(32)
        with patch.dict("os.environ", {access.SETTING: password}):
            app = self.screen()
            app.text_input[0].set_value(password)
            app.button[0].click().run()
            self.assertIn("Private", [x.label for x in app.button])
            other = self.screen()
            other.text_input[0].set_value("wrong")
            other.button[0].click().run()
            self.assertTrue(other.error)
            self.assertNotIn("Private", [x.label for x in other.button])
            with patch.dict("os.environ", {access.SETTING: secrets.token_urlsafe(32)}):
                app.run()
                self.assertFalse(app.exception)
                self.assertNotIn("Private", [x.label for x in app.button])

    def test_password_only_and_expired_session(self):
        password = secrets.token_urlsafe(32)
        with patch.dict("os.environ", {access.SETTING: password}):
            app = self.screen()
            self.assertFalse(app.file_uploader)
            app.text_input[0].set_value(password)
            app.button[0].click().run()
            self.assertIn("Private", [x.label for x in app.button])
            app.session_state["_owner_until"] = 0
            app.run()
            self.assertFalse(app.exception)
            self.assertNotIn("Private", [x.label for x in app.button])
            self.assertTrue(app.text_input)
