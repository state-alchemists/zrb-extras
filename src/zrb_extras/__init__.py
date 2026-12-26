"""zrb-extras: the `speak` tool, the YouTube transcript tool, and the rest.

zrb loads this package by name -- `ZRB_INIT_MODULES=zrb_extras` -- so the package is the
entry point and there is no separate init module. `zrb_side.py` holds what loading it
registers; it is imported only when zrb with its plugin facade is there.
"""

try:
    import zrb.plugin  # noqa: F401
except ModuleNotFoundError:
    # No zrb, or a zrb older than the facade: the tools can still be imported directly.
    pass
else:
    from zrb_extras import zrb_side  # noqa: F401
