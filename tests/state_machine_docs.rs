use ecociel_agent_harness::{EDGES, EventKind as E, State, State as S};

const STATES: [State; 11] = [
    S::Start,
    S::Compose,
    S::Model,
    S::Gate,
    S::Tools,
    S::Verify,
    S::Suspended,
    S::Closing,
    S::Done,
    S::Stopped,
    S::Failed,
];

fn render_table() -> String {
    let mut out = String::from("| From | Event | To |\n|---|---|---|\n");
    for &(from, kind, to) in EDGES {
        if matches!(kind, E::RunClaimed | E::RunStopping) {
            continue;
        }
        let to: Vec<String> = to.iter().map(|s| format!("`{}`", s.as_str())).collect();
        out += &format!(
            "| `{}` | `{}` | {} |\n",
            from.as_str(),
            kind.as_str(),
            to.join(", ")
        );
    }
    out
}

#[test]
fn docs_table_matches_edges() {
    let doc = include_str!("../docs/state-machine.md");
    let (_, rest) = doc.split_once("<!-- transitions -->").expect("open marker");
    let (region, _) = rest
        .split_once("<!-- /transitions -->")
        .expect("close marker");
    let want = render_table();
    assert_eq!(
        region.trim(),
        want.trim(),
        "\ndocs:\n{region}\nEDGES:\n{want}"
    );
    for state in STATES {
        let name = format!("`{}`", state.as_str());
        assert!(doc.contains(&name), "docs never mention {name}");
    }
}
