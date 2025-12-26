# Edit Rules for Repeated Objects (重复物体场景)

## Successful Patterns

### Reduce Object Count
- **Action**: `shrink_horizontal` or `shrink_vertical`
- **Prompt Template**: "Reduce the number of [object] from X to Y while keeping their size and appearance unchanged"
- **Examples**:
  - "Reduce the number of columns from 5 to 3 while keeping their style unchanged"
  - "Reduce the number of fish from 8 to 5 while maintaining their size"

### Compress Spacing
- **Action**: `shrink_horizontal` or `shrink_vertical`
- **Prompt Template**: "Compress the [direction] spacing between [objects] by X% while keeping objects intact"

## Critical Rules
1. **NEVER change individual object's aspect ratio**
2. **Be specific about quantities** (from X to Y)
3. **Preserve object appearance**


## Auto-Distilled Patterns (2025-12-26)

### shrink_horizontal
**Pattern**: Reduce object count and/or compress spacing in the background while preserving foreground elements.
**Template**: Reduce the number of [objects] in the [background location] from [original count] to [new count] and [optionally: compress horizontal spacing] while keeping [foreground objects] intact.
**Example**: Reduce the number of trees in the background from 30 to 15 while keeping the foreground elements intact.

*These patterns were automatically extracted from successful cases*


## Auto-Distilled Patterns (2025-12-26)

### shrink_horizontal
**Pattern**: Prompts consistently specify reducing repeated object count and/or compressing horizontal spacing within a defined region, often with appearance or other object constraints.
**Template**: Reduce the number of [objects] in [location] from [X] to [Y] and/or Compress horizontal spacing between [objects] in [location], while [constraints].
**Example**: Reduce the number of cyclists in the background from 50 to 30 while keeping their size and appearance unchanged.

*These patterns were automatically extracted from successful cases*


## Auto-Distilled Patterns (2025-12-26)

### shrink_horizontal
**Pattern**: Reduce object count and/or compress horizontal spacing in a specified area, preserving other attributes.
**Template**: [Reduce count X to Y / Compress spacing] of [objects] in [area], keeping [attribute] unchanged.
**Example**: Reduce 20 cyclists in background to 10, keeping size unchanged.

*These patterns were automatically extracted from successful cases*
