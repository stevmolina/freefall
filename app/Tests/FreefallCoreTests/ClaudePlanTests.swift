import Foundation
import Testing
@testable import FreefallCore

@Suite struct ClaudePlanTests {
    func status(_ plan: String, method: String = "claude.ai", provider: String = "firstParty", loggedIn: String = "true") -> String {
        #"{"loggedIn": \#(loggedIn), "authMethod": "\#(method)", "apiProvider": "\#(provider)", "email": "someone@example.com", "subscriptionType": "\#(plan)"}"#
    }

    @Test func providerIsKeyFreeNotScriptedAndNotTheDefault() {
        let p = BrainLaunch.provider(named: ClaudePlan.providerName)
        #expect(p.vendor == "claude-plan" && p.keyAccount == nil && !p.scripted)
        #expect(BrainLaunch.spec(provider: p.name, model: p.defaultModel) == "claude-plan:haiku")
        #expect(BrainLaunch.providers[0].name != ClaudePlan.providerName)  // off unless picked
        #expect(!BrainLaunch.keyAccounts.contains { $0.contains("CLAUDE") })
        // The saved Anthropic API key is not handed to the brain for this option.
        #expect(!BrainLaunch.brainKeyAccounts(provider: p.name, liveProvider: "").contains("ANTHROPIC_API_KEY"))
    }

    @Test func statusBecomesACategory() {
        #expect(ClaudePlan.classify(exitCode: 0, output: status("team")) == .plan)
        #expect(ClaudePlan.classify(exitCode: 0, output: "note\n" + status("enterprise") + "\n") == .plan)
        for plan in ["free", "pro", "max", "ultra", "something-new"] {
            #expect(ClaudePlan.classify(exitCode: 0, output: status(plan)) == .otherPlan)
        }
        #expect(ClaudePlan.classify(exitCode: 0, output: status("team", method: "api_key")) == .apiKey)
        #expect(ClaudePlan.classify(exitCode: 0, output: status("team", provider: "bedrock")) == .apiKey)
        #expect(ClaudePlan.classify(exitCode: 0, output: status("team", loggedIn: "false")) == .signedOut)
        #expect(ClaudePlan.classify(exitCode: 1, output: status("team")) == .signedOut)
        for bad in ["", "not json", "}{", "{}", status("")] {
            #expect(ClaudePlan.classify(exitCode: 0, output: bad) == .unknown, "\(bad)")
        }
    }

    @Test func onlyATeamOrEnterpriseSignInIsUsableAndNoTextLeaks() {
        for s in [ClaudePlan.SignIn.unchecked, .missing, .plan, .otherPlan, .apiKey, .signedOut, .unknown] {
            #expect(s.usable == (s == .plan))
            #expect(!s.summary.isEmpty && !s.summary.contains("@"))
        }
        #expect(ClaudePlan.explainer.contains("never reads your Claude sign-in"))
    }

    @Test func disclosureNamesAnthropic() {
        #expect(Disclosure.recipients(provider: ClaudePlan.providerName, liveProvider: nil, openAIKey: false) == ["Anthropic"])
    }

    @Test func offeredAfterChatGPTAndRestoresTheProviderFromBefore() {
        let none: (String) -> Bool = { _ in false }
        #expect(ModelChoice.offer(provider: "Demo", chatgpt: .missing, claude: .plan, keySaved: none)?.provider
                == ClaudePlan.providerName)
        #expect(ModelChoice.offer(provider: "Demo", chatgpt: .chatgpt, claude: .plan, keySaved: none)?.provider
                == ChatGPTPlan.providerName)
        #expect(ModelChoice.offer(provider: "Demo", chatgpt: .missing, claude: .otherPlan, keySaved: none)?.provider == nil)
        #expect(ModelChoice.offer(provider: ClaudePlan.providerName, chatgpt: .chatgpt, claude: .plan, keySaved: none) == nil)
        #expect(ModelChoice.providerAfterPlanOff(previous: ClaudePlan.providerName) == "OpenAI")
        #expect(ModelChoice.providerAfterPlanOff(previous: "Gemini") == "Gemini")
    }
}
