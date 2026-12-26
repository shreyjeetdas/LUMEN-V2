"""Exercise the local provider using synthetic evidence only."""

import asyncio

from app.config import cfg
from app.generate import answer, models


async def main():
    assert cfg.ollama_model in (await models())["ollama"]
    for question, expected in [
        ("What pressure does OR-492 tolerate?", "answered"),
        ("Who is the mayor of Lisbon?", "insufficient"),
    ]:
        times = {}
        body, links, status, warning, _ = await answer(
            question,
            [
                dict(
                    name="fixture.txt",
                    body="The OR-492 controller tolerates 47 kPa of pressure.",
                    page=None,
                    section="",
                )
            ],
            "ollama",
            cfg.ollama_model,
            times,
        )
        print(status, body, warning, times, flush=True)
        assert status == expected
        if status == "answered":
            assert "47" in body and "47 kPa" in links["S1"]["body"]


asyncio.run(main())
