# Security policy

Security fixes target the latest stable release. A release candidate is
prerelease software; older versions receive no promised backports.

Report a suspected vulnerability privately: open the repository's **Security**
tab and choose **Report a vulnerability**. Don't post details in a public issue.
If that button is ever missing, open an issue that only asks for a private way
to send the report, with no exploit, sensitive data or credentials in it. This
project does not promise a response-time SLA.

Include affected versions, a minimal reproduction, impact, and whether the
problem requires an explicitly enabled external model/DLL override. Share
privacy-safe diagnostics only; never include audio recordings, authentication
tokens, environment files, or private device names by default.

Release checks include RustSec (`cargo audit` on the workspace `Cargo.lock`),
hash-locked Python dependency audits (`pip-audit` on runtime and dev locks),
extracted-package and MSI upgrade smoke tests, and a corresponding-source
check that downloads each copyleft source archive hosted on the project's
source release and compares it with its pinned SHA-256. These checks do not
certify the absence of vulnerabilities. Native code and opted-in external DLLs
run with the application's permissions; external overrides must come from
trusted sources. Optional Windows Direct APO registration stages binaries into
an administrator-owned folder and writes its rollback journal under a
SYSTEM/Administrators-only directory so `audiodg.exe` never loads user-writable
code.
