# Login and Authentication Issues

The most common cause of "password is wrong after reset" is that the reset
link was opened in a different browser session than the one being used to log
in. Ask the customer to complete the reset and login in the same browser.

If two-factor codes are not arriving by SMS, check whether the phone number on
file is correct and whether the carrier is on the known-delivery-issue list.
As a workaround, backup codes generated at enrollment can be used, and
authenticator-app 2FA is more reliable than SMS.

SSO redirect loops almost always indicate a clock skew between the identity
provider and our servers, or a stale session cookie. Ask the customer to clear
cookies for the domain and retry. If it persists, escalate to the identity
team with the SAML response captured from the browser network tab.

Suspended accounts are triggered automatically by the fraud system. Support
agents cannot unsuspend directly; these must be escalated to Trust and Safety.
