"""Shared presentation wrapper. Navigation reflects the surface being rendered."""

from pathlib import Path

UI = Path(__file__).parent / "ui"


def header(workspace: bool = False) -> str:
    navigation = (
        (UI / "navigation.html").read_text()
        if workspace
        else (
            '<nav class="public-nav" aria-label="Information">'
            '<a href="?page=privacy">Privacy</a><a href="?page=terms">Terms</a></nav>'
        )
    )
    return (
        (UI / "header.html")
        .read_text()
        .replace("<!-- HOME -->", "#story" if workspace else "?page=signin")
        .replace("<!-- NAVIGATION -->", navigation)
    )


def footer() -> str:
    return (UI / "footer.html").read_text()


def shell(content: str, *, workspace: bool = False, component: bool = False) -> str:
    skip = (
        '<button type="button" class="skip" data-variant="ghost">Skip to content</button>'
        if component or workspace
        else '<a class="skip" href="#mainContent">Skip to content</a>'
    )
    return (
        (UI / "shell.html")
        .read_text()
        .replace("<!-- SKIP -->", skip)
        .replace("<!-- HEADER -->", header(workspace))
        .replace("<!-- FOOTER -->", footer())
        .replace("<!-- PAGE -->", content)
    )
