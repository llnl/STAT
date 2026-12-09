"""Build the full user guide from the Markdown sources."""

import sys
import re
import posixpath
from pathlib import Path

# Load the shared settings into the namespace Sphinx reads.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sphinx_config import *  # noqa: F403

root_doc = "stat_userguide"
html_sidebars = {"**": ["about.html", "searchbox.html", "guide-nav.html"]}
html_context = {
    "guide_navigation": [
        (None, [("About", "stat_auspice", "")]),
        ("Introduction", [
            ("Overview", "stat_introduction", ""),
            ("How It Works", "stat_overview", ""),
        ]),
        ("Installation", [
            ("Install STAT", "stat_dependencies", ""),
            ("Standalone GUI", "remote/gui-install", ""),
        ]),
        ("Using STAT", [
            ("stat-cl", "stat_description", ""),
            ("stat-gui", "statgui_description", ""),
            ("stat-view", "statview_description", ""),
            ("PyStack", "stat_description", "pystack"),
            ("Batch Jobs", "stat_at_scale", "running-stat-in-a-batch-script"),
            ("At Scale", "stat_at_scale", "running-stat-at-scale"),
        ]),
        ("Remote Connect", [
            ("SSH Setup", "remote/remote-connect", "install-on-the-cluster-and-on-your-desktop"),
            ("Remote GUI", "remote/remote-connect", "standalone-desktop-gui"),
            ("Remote CLI", "remote/remote-connect", "using-the-remote-connect-cli"),
            ("Compute Nodes", "remote/remote-connect", "connect-through-a-login-node-to-a-compute-node"),
            ("Sessions", "remote/remote-connect", "sessions-and-connection-loss"),
        ]),
        ("Configuration", [
            ("Preferences", "stat_preference_files", ""),
            ("Environment Variables", "stat_preference_files", "environment-variables"),
        ]),
        ("Tools", [
            ("stat-script", "stat_script_description", ""),
            ("stat-bench", "statbench_description", ""),
            ("DySectAPI", "dysectapi_overview", ""),
        ]),
        ("Troubleshooting", [("FAQ", "stat_troubleshoot", "")]),
        ("Development", [
            ("Testing", "development/tests", ""),
            ("CI Image", "development/ci-image/README", ""),
            ("Integration Tests", "development/integration/README", ""),
            ("Check Format", "development/integration/TEST-CHECKS-FORMAT", ""),
            ("Build Docs", "development/build-docs", ""),
        ]),
        (None, [
            ("Changelog", "stat_changelog", ""),
            ("Bibliography", "stat_bibliography", ""),
        ]),
    ],
}

# Sphinx discovers only chapter pages. They include the remaining sources.
include_patterns = [
    "stat_userguide.md",
    "stat_auspice.md",
    "stat_introduction.md",
    "stat_overview.md",
    "stat_changelog.md",
    "stat_dependencies.md",
    "stat_description.md",
    "ray-support.md",
    "statview_description.md",
    "statgui_description.md",
    "stat_gpu_debugging.md",
    "stat_preference_files.md",
    "dysectapi_overview.md",
    "stat_at_scale.md",
    "statbench_description.md",
    "stat_script_description.md",
    "stat_troubleshoot.md",
    "stat_bibliography.md",
    "remote/*.md",
    "development/*.md",
    "development/ci-image/README.md",
    "development/integration/*.md",
    "development/integration/*/README.md",
]


def rewrite_external_links(app, docname, source):
    """Resolve repository-relative links in the guide's linked source files."""
    replacements = {
        "remote/remote-connect": {
            "../INSTALL": "../stat_dependencies.md",
            "../scripts/gui/README.md": "gui-install.md",
            "src/figs/": "../figs/",
            "[Slurm Job Attachment](src/stat_troubleshoot.md#slurm-job-attachment)":
                "{ref}`Slurm Job Attachment <slurm-job-attachment>`",
        },
        "remote/gui-install": {"../../doc/remote-connect.md": "remote-connect.md"},
        "development/tests": {"integration/README.md": "integration/README.md"},
    }
    for old, new in replacements.get(docname, {}).items():
        source[0] = source[0].replace(old, new)
    if docname.startswith(("development/", "remote/")):
        def absolute_doc_link(match):
            target = match.group(2)
            path = posixpath.normpath(posixpath.join(posixpath.dirname(docname), target))
            return "{doc}`" + match.group(1) + " </" + path[:-3] + ">`"
        source[0] = re.sub(r"\[([^\]]+)\]\(([^)#]+\.md)\)", absolute_doc_link, source[0])


def setup(app):
    app.connect("source-read", rewrite_external_links)

project = "STAT User Guide"
html_title = project
author = (
    "Gregory L. Lee, Dorian C. Arnold, Dong H. Ahn, Bronis R. de Supinski, "
    "Nicklas B. Jensen, Sven Karlsson, Matthew P. LeGendre, Barton P. Miller, "
    "Niklas Q. Nielsen, Martin Schulz"
)
today = "2020-09-15"

latex_documents = [
    (
        root_doc,
        "stat_userguide.tex",
        "STAT: Stack Trace Analysis Tool",
        author.replace(", ", r"\\"),
        "manual",
    ),
]
