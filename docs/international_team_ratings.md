# International / World Cup Team Ratings

`data/world_cup_team_ratings.csv` is an offline, no-key ratings input for national-team soccer projections. It exists so World Cup/international matchups such as Mexico vs South Korea do not fall back to neutral `attack=1.0`, `defense=1.0`, or missing local rows.

## Fields

- `team`: team name used by fixtures/model inputs.
- `elo`: national-team Elo prior.
- `attack`: multiplier on the team's own expected goals (`>1` stronger attack).
- `defense`: multiplier on the opponent's expected goals (`<1` stronger defense).
- `tempo`: multiplier for match-total environment (`>1` more open/high-event; `<1` lower-event).
- `confederation`: descriptive metadata.
- `provenance`: row-level source/assumption note.

## Provenance

- Elo source: World Football Elo Ratings (`https://eloratings.net/`), a public national-team Elo table. The Mexico/South Korea regression values are explicitly captured from the source page used in the prior incident review: Mexico `1881`, South Korea `1786`.
- Existing local priors: `data/sample_team_ratings.csv` already held broad example ratings for Brazil, Argentina, France, England, USA, Mexico, Japan, and Croatia; the new file keeps that schema compatible and extends it to a broader international set.
- Attack/defense/tempo are **approximate modeling assumptions**, not sourced official statistics. They are tier/style priors intended to avoid neutral defaults when richer xG/shot/lineup feeds are unavailable. Treat them as transparent priors until replaced by audited data feeds.

## Validation

`load_ratings()` validates:

- required `team` and `elo` columns;
- no duplicate team names;
- numeric fields;
- Elo in `[1000, 2400]`;
- `attack`, `defense`, and `tempo` in `[0.70, 1.30]`.

`load_world_cup_ratings()` loads `data/world_cup_team_ratings.csv` by default.

## Modeling note

`soccer_edge.ratings.project_lambdas()` now applies the geometric mean of the two teams' `tempo` values to both teams' expected-goal lambdas, clamped to `[0.80, 1.20]`. Existing ratings files without a `tempo` column still load with `tempo=1.0` for backward compatibility.
