"""A small general starting policy. Learn better tools and tactics from play."""
import time
from sdk import game


def main():
    while True:
        state = game("self")
        unit, core = state.get("unit"), state.get("core")
        if unit and core:
            area = game("area", x=core["x"], y=core["y"], radius=8)
            deposits = [t for t in area["tiles"] if t.get("ore") in ("copper", "lead") and t["block"] == "air"]
            if deposits:
                def priority(tile):
                    stock = core.get("items", {}).get(tile["ore"], 0)
                    return stock, abs(tile["x"]-unit["x"]) + abs(tile["y"]-unit["y"])
                ore = min(deposits, key=priority)
                try:
                    game("mine", x=ore["x"], y=ore["y"])
                except ValueError:
                    pass
        time.sleep(1)


if __name__ == "__main__":
    main()
