"""Contrôle des nœuds et de leurs connexions sans GPU ni poids."""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()) if len(sys.argv) > 1 else "/opt/ComfyUI")
import comfy.options
comfy.options.enable_args_parsing()
sys.argv = ["main.py", "--cpu", "--disable-api-nodes"]
import utils.extra_config
import nodes
import server

async def check():
    server.PromptServer(asyncio.get_running_loop())
    await nodes.init_extra_nodes(init_api_nodes=False)
    mapping = nodes.NODE_CLASS_MAPPINGS
    paths = sorted((Path(__file__).resolve().parents[1] / "workflows").glob("*.json"))
    assert len(paths) == 4
    for path in paths:
        graph = json.loads(path.read_text())
        for key, spec in graph.items():
            node = mapping[spec["class_type"]]
            schema = node.INPUT_TYPES()
            required = schema.get("required", {})
            fields = {**required, **schema.get("optional", {})}
            assert required.keys() <= spec["inputs"].keys() <= fields.keys(), (path, key, fields.keys())
            for name, value in spec["inputs"].items():
                kind = fields[name][0]
                if isinstance(value, list):
                    src, index = value
                    actual = mapping[graph[src]["class_type"]].RETURN_TYPES[index]
                    assert actual == kind, (path, key, name, actual, kind)
                elif isinstance(kind, (list, tuple)) and kind and not name.endswith(("_name", "_file")) and name != "image":
                    assert value in kind, (path, key, name, value)
        print(path.name, "OK")

asyncio.run(check())

