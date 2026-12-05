"""Conservative collection-error diagnostics; exit codes alone prove no cause."""

import re
import shlex

COLLECTION_EXCEPTIONS = (
    "SyntaxError", "IndentationError", "TabError", "NameError", "AttributeError",
    "ImportError", "ModuleNotFoundError", "TypeError", "CollectionError",
)


def collection_exception(raw):
    text = re.sub(rb"\x1b\[[0-9;]*m", b"", raw)
    if not (b"ERROR collecting" in text or b"ImportError while loading conftest" in text
            or b"ERROR: found no collectors for" in text):
        return None
    match = re.search(rb"(?m)^(?:E\s+)?(" + b"|".join(x.encode() for x in COLLECTION_EXCEPTIONS)
                      + rb"):.*$", text)
    # The clean, unpatched control is the causal evidence. Exception names are
    # diagnostic only: projects and plugins use many collection-time exception
    # classes (for example re.error, ValueError and KeyError).
    return match.group(1).decode() if match else "CollectionError"


def collection_command(command):
    """Only transform a single pytest invocation, never an arbitrary shell recipe."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    # shlex.join() quotes every reconstructed argument. Reject actual shell
    # operators, but do not reject operator-looking characters inside an
    # already quoted pytest node id such as ``test_x[<lambda>]``.
    operators = {";", "|", "||", "&", "&&", "<", ">", "<<", ">>"}
    if not tokens or any(token in operators or "$(" in token for token in tokens):
        return None
    executable = tokens[0].rsplit("/", 1)[-1]
    if executable not in {"pytest", "py.test"} and not (
        executable.startswith("python") and tokens[1:3] == ["-m", "pytest"]
    ):
        return None
    # After pytest's -- separator, every token is a test path, including flags.
    position = tokens.index('--') if '--' in tokens else len(tokens)
    return shlex.join(tokens[:position] + ['--collect-only', '--color=no'] + tokens[position:])
