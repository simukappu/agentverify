// The sample's AgentCore Policy for the renewal gateway: a renewal of at most 30 days.
// (The sample names the action "renewal-server-target___renew_book" and pins the resource to the gateway's ARN.)
@id("renewal_period_at_most_30_days")
permit (
    principal,
    action == AgentCore::Action::"renew_book",
    resource
) when {
    context.input.renewal_period <= 30
};
