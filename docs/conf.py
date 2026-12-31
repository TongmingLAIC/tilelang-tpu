import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, unquote

from docutils import nodes
from sphinx import addnodes

# -- General configuration ------------------------------------------------

docs_root = Path(__file__).resolve().parent
repo_root = docs_root.parent
sys.path.insert(0, str(repo_root))

autodoc_mock_imports = ["torch", "tilelang.language.ast", "tilelang.language.parser"]

# General information about the project.
project = "TileLang-TPU"
author = "TileLang Contributors"
copyright = f"2025, {author}"

# Version information.
version = release = (repo_root / "VERSION").read_text(encoding="utf-8").strip()

extensions = [
    "sphinx_tabs.tabs",
    "sphinx_toolbox.collapse",
    "sphinxcontrib.httpdomain",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_reredirects",
    "sphinx.ext.mathjax",
    "sphinx.ext.autosummary",
    "myst_parser",
]

source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

myst_enable_extensions = [
    "colon_fence",
    "deflist",
]
myst_heading_anchors = 3

redirects = {"get_started/try_out": "Installation.html"}

language = "en"

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "README.md", "**/*libinfo*", "**/*version*"]

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

# A list of ignored prefixes for module index sorting.
# If true, `todo` and `todoList` produce output, else they produce nothing.
todo_include_todos = False

# -- Options for HTML output ----------------------------------------------

html_theme = "furo"

templates_path = []

html_static_path = ["_static"]


def checkout_ref():
    for args in (["symbolic-ref", "--short", "HEAD"], ["rev-parse", "HEAD"]):
        try:
            return subprocess.check_output(["git", *args],
                                           cwd=repo_root,
                                           text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            continue
    return "main"


source_repository = "https://github.com/" + os.getenv("GITHUB_REPOSITORY",
                                                      "TongmingLAIC/tilelang-tpu")
source_ref = os.getenv("GITHUB_REF_NAME") or checkout_ref()
html_theme_options = {
    "source_repository": source_repository,
    "source_branch": source_ref,
    "source_directory": "docs/",
}


def link_repository_files(app, doctree):
    """Render Markdown links outside the Sphinx source tree as GitHub links."""
    link_types = (addnodes.pending_xref, addnodes.download_reference)
    for node in doctree.findall(lambda node: isinstance(node, link_types)):
        if node.get("reftype") != "myst":
            continue
        target = node["reftarget"]
        if node.get("refdomain") == "doc":
            # MyST stores document targets without their Markdown suffix.
            path = docs_root / f"{target}.md"
            fragment = node.get("reftargetid")
        else:
            path = Path(node.source).parent / unquote(target)
            fragment = None

        path = path.resolve()
        if path.is_relative_to(docs_root):
            continue
        if not path.is_relative_to(repo_root) or not path.is_file():
            continue
        uri = f"{app.config.repository_file_url}/{quote(path.relative_to(repo_root).as_posix())}"
        if fragment:
            uri += f"#{fragment}"
        node.replace_self(nodes.reference("", "", *node[0].children, refuri=uri))


def hide_generated_api_edit_link(app, pagename, templatename, context, doctree):
    if pagename.startswith("api/"):
        context["theme_source_repository"] = ""


def setup(app):
    app.add_config_value("repository_file_url", f"{source_repository}/blob/{quote(source_ref)}",
                         "env")
    # Resolve these links before Sphinx collects downloadable files.
    app.connect("doctree-read", link_repository_files, priority=400)
    app.connect("html-page-context", hide_generated_api_edit_link)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
