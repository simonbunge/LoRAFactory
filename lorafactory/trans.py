"""Read legacy Trans-LoRA kits without creating new transfer work."""

from .retirement import MESSAGE

ACTIONS = {"trans_kit_export": "read", "transfer_kit_inspect": "read"}


def handle(store, action, p):
    if action == "transfer_kit_inspect":
        return {
            "kit": store.get(p["kit_id"], "transfer_kit"),
            "ready": False,
            "reasons": [MESSAGE],
        }
    if action != "trans_kit_export":
        raise ValueError(MESSAGE)
    kit = store.get(p["kit_id"], "transfer_kit")
    return {
        "version": 1,
        "kit": {
            key: value
            for key, value in kit.items()
            if key not in ("id", "kind", "created")
        },
    }
