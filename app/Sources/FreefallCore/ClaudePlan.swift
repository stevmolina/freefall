import Foundation

/// "Use my Claude subscription": the brain plans through the Claude Code CLI
/// the user installed and signed in with (`claude auth login`). Pure logic
/// here, so it is testable: how to read `claude auth status`.
///
/// Same boundary as `ChatGPTPlan`: Freefall never installs or changes the CLI,
/// never opens its credential files and never sees a token. Anthropic's terms
/// do not let other apps route requests through a Free, Pro, Max or Ultra plan,
/// so only a Team or Enterprise sign-in can be used; the brain checks the same
/// again before it sends anything (src/freefall/providers/claude_plan.py).
public enum ClaudePlan {
    /// The name in the provider list (BrainLaunch.providers) and in UserDefaults.
    public static let providerName = "Claude plan"

    /// The one line shown next to the option.
    public static let explainer =
        "Plans with your Claude Team or Enterprise plan through the Claude Code CLI you signed in with. No API key; Freefall only runs the CLI and never reads your Claude sign-in."

    public enum SignIn: Equatable, Sendable {
        case unchecked, missing, plan, otherPlan, apiKey, signedOut, unknown

        /// One plain sentence for Settings and onboarding.
        public var summary: String {
            switch self {
            case .unchecked: return "Checking for the Claude Code CLI"
            case .missing: return "Claude Code CLI not found. Install it, then run claude auth login in Terminal."
            case .plan: return "Claude Code CLI found, signed in with a Team or Enterprise plan."
            case .otherPlan: return "Anthropic does not let other apps use this Claude plan. Use an Anthropic API key instead."
            case .apiKey: return "Claude Code is not using a Claude plan. Run claude auth login in Terminal."
            case .signedOut: return "Claude Code CLI found but not signed in. Run claude auth login in Terminal."
            case .unknown: return "Claude Code CLI found; could not tell if it is signed in."
            }
        }

        /// The option can be turned on only with a Team or Enterprise sign-in.
        public var usable: Bool { self == .plan }
    }

    /// `claude auth status` -> a category. The output (it holds an email
    /// address) is never kept. Kept in step with `classify_status` in the brain.
    public static func classify(exitCode: Int32, output: String) -> SignIn {
        guard exitCode == 0 else { return .signedOut }
        guard let start = output.firstIndex(of: "{"), let end = output.lastIndex(of: "}"), start < end,
              let obj = try? JSONSerialization.jsonObject(with: Data(output[start...end].utf8)) as? [String: Any],
              let loggedIn = obj["loggedIn"] as? Bool
        else { return .unknown }
        guard loggedIn else { return .signedOut }
        guard let method = obj["authMethod"] as? String, let provider = obj["apiProvider"] as? String
        else { return .unknown }
        guard method == "claude.ai", provider == "firstParty" else { return .apiKey }
        guard let plan = obj["subscriptionType"] as? String, !plan.isEmpty else { return .unknown }
        return ["team", "enterprise"].contains(plan.lowercased()) ? .plan : .otherPlan
    }
}
