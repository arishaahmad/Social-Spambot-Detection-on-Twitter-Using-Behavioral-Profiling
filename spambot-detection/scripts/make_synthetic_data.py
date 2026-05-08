"""
Generate synthetic Cresci-2017-shaped data so the full pipeline can be
exercised end-to-end without a real dataset on disk.

Each subset gets a `users.csv` under data/raw/<subset>/, with column names
that match the real Cresci-2017 schema. Class-conditional distributions are
designed so the four classes are reasonably separable — the pipeline should
hit all hypothesis thresholds under this synthetic load.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/raw")

CLASS_RECIPES = {
    # subset name           : (n, dict of distributional knobs)
    "genuine_accounts":      dict(n=900, followers=(200, 800), friends=(150, 400),
                                  statuses=(1500, 2000), favourites=(800, 1500),
                                  listed=(3, 5), age_days=(800, 600),
                                  verified_p=0.05, profile_img_p=0.95,
                                  description_p=0.85, url_p=0.55),
    "social_spambots_1":     dict(n=400, followers=(120, 200), friends=(800, 500),
                                  statuses=(2500, 1500), favourites=(50, 80),
                                  listed=(1, 2), age_days=(400, 200),
                                  verified_p=0.0, profile_img_p=0.7,
                                  description_p=0.55, url_p=0.20),
    "social_spambots_2":     dict(n=350, followers=(100, 180), friends=(700, 400),
                                  statuses=(2000, 1200), favourites=(40, 60),
                                  listed=(1, 2), age_days=(380, 180),
                                  verified_p=0.0, profile_img_p=0.65,
                                  description_p=0.50, url_p=0.18),
    "social_spambots_3":     dict(n=300, followers=(110, 190), friends=(650, 350),
                                  statuses=(1800, 1100), favourites=(45, 70),
                                  listed=(1, 2), age_days=(360, 170),
                                  verified_p=0.0, profile_img_p=0.6,
                                  description_p=0.45, url_p=0.15),
    "traditional_spambots_1": dict(n=250, followers=(15, 25), friends=(50, 80),
                                   statuses=(8000, 3000), favourites=(2, 5),
                                   listed=(0, 1), age_days=(300, 150),
                                   verified_p=0.0, profile_img_p=0.3,
                                   description_p=0.10, url_p=0.05),
    "fake_followers":        dict(n=800, followers=(5, 10), friends=(20, 40),
                                  statuses=(8, 15), favourites=(2, 5),
                                  listed=(0, 0), age_days=(180, 120),
                                  verified_p=0.0, profile_img_p=0.4,
                                  description_p=0.15, url_p=0.05),
}

CRAWLED_AT = "2017-04-01"


def _gen_subset(name: str, recipe: dict, rng: np.random.Generator) -> pd.DataFrame:
    n = recipe["n"]
    def lognorm(mean: float, sd: float) -> np.ndarray:
        # Sample non-negative integers around `mean` with spread `sd`.
        x = rng.normal(loc=mean, scale=sd, size=n)
        return np.clip(x.astype(int), 0, None)

    age = lognorm(*recipe["age_days"])
    age = np.clip(age, 30, None)
    crawled = pd.Timestamp(CRAWLED_AT)
    created = [crawled - pd.Timedelta(days=int(a)) for a in age]

    has_desc = (rng.random(n) < recipe["description_p"]).astype(int)
    has_url = (rng.random(n) < recipe["url_p"]).astype(int)
    has_img = (rng.random(n) < recipe["profile_img_p"]).astype(int)

    df = pd.DataFrame({
        "id": rng.integers(1_000_000_000, 9_999_999_999, n),
        "followers_count": lognorm(*recipe["followers"]),
        "friends_count": lognorm(*recipe["friends"]),
        "statuses_count": lognorm(*recipe["statuses"]),
        "favourites_count": lognorm(*recipe["favourites"]),
        "listed_count": lognorm(*recipe["listed"]),
        "created_at": [c.strftime("%a %b %d %H:%M:%S +0000 %Y") for c in created],
        "crawled_at": CRAWLED_AT,
        "verified": (rng.random(n) < recipe["verified_p"]).astype(int),
        "default_profile_image": 1 - has_img,  # 1 = HAS NOT set custom image
        "description": np.where(has_desc == 1,
                                ["bio text"] * n,
                                [""] * n),
        "url": np.where(has_url == 1,
                        ["http://example.com"] * n,
                        [""] * n),
    })
    return df


def main() -> None:
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    for subset, recipe in CLASS_RECIPES.items():
        sub_dir = OUT / subset
        sub_dir.mkdir(parents=True, exist_ok=True)
        df = _gen_subset(subset, recipe, rng)
        df.to_csv(sub_dir / "users.csv", index=False)
        print(f"  {subset:<26} {len(df):>5} rows → {sub_dir/'users.csv'}")


if __name__ == "__main__":
    main()
