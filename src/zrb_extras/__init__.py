"""zrb-extras: the `speak` tool, the YouTube transcript tool, and the rest.

Importing the package registers nothing, so a project that imports a tool from
`zrb_extras.llm.tool` and adds it itself does not get it twice. zrb loads the
registration by name -- `ZRB_INIT_MODULES=zrb_extras.zrb_init`.
"""
