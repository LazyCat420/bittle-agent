"""The documentation page is served by the app itself (a doc nobody can open is a doc nobody corrects)."""

from fastapi.testclient import TestClient

from app.main import DOCS_DIR, app


def test_documentation_is_served_with_media():
    with TestClient(app) as c:
        r = c.get("/documentation", follow_redirects=False)
        assert r.status_code == 307 and r.headers["location"] == "/documentation/"
        page = c.get("/documentation/")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"]
        assert "Bittle" in page.text and "rl-walking-training" in page.text
        gif = next((DOCS_DIR / "media" / "rl-training").glob("*.gif"))
        m = c.get(f"/documentation/media/rl-training/{gif.name}")
        assert m.status_code == 200 and m.headers["content-type"].startswith("image/gif")


def test_missing_index_reports_the_exact_build_command(tmp_path, monkeypatch):
    """503 must say HOW to build the page, not just that it is missing (TCK-1012)."""
    import app.main as main_mod

    monkeypatch.setattr(main_mod, "DOCS_DIR", tmp_path)
    with TestClient(main_mod.app) as c:
        r = c.get("/documentation/")
        assert r.status_code == 503
        body = r.json()
        assert body["build_command"] == "python3 documentation/build_docs.py"
        assert body["detail"] == ("documentation/index.html is not built: "
                                  "run python3 documentation/build_docs.py")
        assert "python3 documentation/build_docs.py" in body["panel"]
