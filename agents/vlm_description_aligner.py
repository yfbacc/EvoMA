"""Spatial constraint aggregation for environment image generation.

This module merges spatial descriptions from multiple shots of the same environment into
a unified canonical description. It does not modify character, environment, noteworthy,
or storyboard text after reference images are generated.
"""

import asyncio
import logging
from collections import defaultdict
from typing import Dict, List, Tuple

from langchain.chat_models.base import BaseChatModel

from agentic_memory.utils import vlm_invoke_with_retry
from interfaces import EnvironmentInScene, ShotBriefDescription

logger = logging.getLogger(__name__)


AGGREGATE_SPATIAL_PROMPT = """\
[Role]
You are an expert spatial layout analyst for film production.

[Task]
Multiple shots in the storyboard take place in the same environment. Each shot describes
the spatial layout from its own camera angle. Your job is to merge these descriptions into
a SINGLE canonical spatial description of the environment that is consistent and complete.

[Input]
Environment: {env_identifier}
Environment description: {env_description}

Shot spatial descriptions:
{shot_spatial_descriptions}

[Output]
Return a single consolidated spatial description that:
1. Resolves any contradictions by preferring descriptions that are repeated or more
   compatible with the environment identity.
2. Uses absolute positions within the environment, such as "desk against the left wall".
3. Includes only location-level spatial elements: room structure, fixed furniture,
   permanent fixtures, lighting/weather/time cues, location-level damage, and broad
   spatial arrangement.
4. Does NOT include movable or holdable story props such as cups, phones, keys,
   baskets, bouquets, weapons, letters, bags, balls, or food unless they are fixed set
   dressing or have caused visible location-level damage.
5. Does NOT describe character placement, character poses, hand-held objects, or
   temporary prop positions.
6. Is written as a single paragraph, not a bullet list.
7. Matches the language used in the shot descriptions.

Output ONLY the consolidated spatial description, nothing else."""


class VLMDescriptionAligner:
    """Aggregates environment spatial descriptions for generated reference images."""

    def __init__(self, chat_model: BaseChatModel):
        self.chat_model = chat_model

    async def aggregate_spatial_constraints(
        self,
        storyboard: List[ShotBriefDescription],
        environments: List[EnvironmentInScene],
    ) -> Dict[str, str]:
        """Merge shot-level spatial descriptions by environment.

        Returns:
            Dict mapping environment identifier to consolidated spatial description.
        """
        env_shots: Dict[int, List[ShotBriefDescription]] = defaultdict(list)
        for shot in storyboard:
            env_idx = getattr(shot, "env_idx", -1)
            if env_idx is None or env_idx < 0:
                continue
            env_shots[env_idx].append(shot)

        results: Dict[str, str] = {}
        tasks = []

        for env_idx, shots in env_shots.items():
            if env_idx >= len(environments):
                continue
            env = environments[env_idx]

            spatial_descs = [
                f"Shot {shot.idx}: {shot.visual_desc}"
                for shot in shots
                if getattr(shot, "visual_desc", None)
            ]

            if len(spatial_descs) <= 1:
                results[env.identifier_in_scene] = (
                    spatial_descs[0].split(": ", 1)[1] if spatial_descs else ""
                )
                continue

            tasks.append(
                self._aggregate_one_environment(
                    env=env,
                    shot_spatial_descriptions="\n".join(spatial_descs),
                )
            )

        if tasks:
            aggregated = await asyncio.gather(*tasks)
            for env_id, spatial_desc in aggregated:
                results[env_id] = spatial_desc

        logger.info(
            "Aggregated spatial constraints for %d environments.", len(results)
        )
        return results

    async def _aggregate_one_environment(
        self,
        env: EnvironmentInScene,
        shot_spatial_descriptions: str,
    ) -> Tuple[str, str]:
        prompt = AGGREGATE_SPATIAL_PROMPT.format(
            env_identifier=env.identifier_in_scene,
            env_description=(
                f"Location: {env.location_type}. {env.static_features}. "
                f"State description: {env.state_description}"
            ),
            shot_spatial_descriptions=shot_spatial_descriptions,
        )
        messages = [{"role": "user", "content": prompt}]

        try:
            response = await vlm_invoke_with_retry(
                self.chat_model,
                messages,
                label=f"Aggregate spatial: {env.identifier_in_scene}",
                timeout=60,
            )
            return env.identifier_in_scene, response.content.strip()
        except TimeoutError:
            logger.warning(
                "Spatial aggregation timed out for %s; using fallback "
                "environment description so generation can continue.",
                env.identifier_in_scene,
            )
        except Exception as exc:
            logger.warning(
                "Spatial aggregation failed for %s (%s); using fallback "
                "environment description so generation can continue.",
                env.identifier_in_scene,
                repr(exc),
            )

        fallback = (
            f"Location: {env.location_type}. {env.static_features}. "
            f"State description: {env.state_description}. "
            f"Storyboard spatial references: {shot_spatial_descriptions}"
        )
        return env.identifier_in_scene, fallback[:2000]
