# Secure Coding Rules (any stack)

## Input & output
- Treat all external input as hostile: request bodies, headers, query params, files, webhooks, queue messages, and even data from your own DB that came from users.
- Validate at the boundary with allow-lists: type, length, range, format, enum. Reject rather than "clean up".
- Encode output for its context: HTML-escape in templates, parameterize SQL/NoSQL, never build shell commands from input (use argument arrays), and use safe path joins that reject `..`.
- Uploads: check size, type by content (not extension), store outside the web root under random names, and scan if required.

## Authentication & authorization
- Use the project's or a well-known auth library. Never roll your own crypto, password hashing, JWT or session handling.
- Authorize **every request, at the object level**: check that the caller may access *this* resource ID (prevents IDOR). Deny by default.
- Enforce authorization on the server. Hiding a UI button is not access control.
- Passwords: slow adaptive hashing (argon2id, bcrypt, scrypt). Tokens: short-lived, scoped, revocable. Compare secrets in constant time.
- Sessions and cookies: `HttpOnly`, `Secure`, `SameSite`. Rotate the session ID on login. Protect state-changing requests against CSRF.

## Web & network
- Set security headers: CSP, HSTS, `X-Content-Type-Options`, frame protection. CORS is an explicit allow-list, never `*` with credentials.
- Outbound requests to user-supplied URLs: block private, loopback and metadata IPs (SSRF), and follow redirects carefully.
- TLS everywhere, with certificate verification on. Never disable it, not even "temporarily".

## Secrets & sensitive data
- No secrets in code, config files, tests, logs, error messages, URLs or client bundles. Load them from a secret store or the environment.
- Minimize PII: collect only what's needed, mask it in logs (`***1234`), encrypt sensitive fields at rest, and respect retention.
- Never put tokens, passwords or PII in log lines, span attributes or metric labels.

## Crypto & randomness
- Use vetted libraries and modern algorithms (AES-GCM, ChaCha20-Poly1305, SHA-256+, Ed25519). No MD5 or SHA-1 for security purposes.
- Use cryptographically secure RNG for tokens, IDs and reset codes. Never a math/random generator.

## Deserialization & dependencies
- Never deserialize untrusted data into arbitrary types (no native object serialization of user input). Use schemas.
- Run the ecosystem's dependency audit in CI. Fix high and critical advisories before release.

## Failure behavior
- Fail closed: on an auth or permission check error, deny. Error messages must not reveal whether a user or email exists.
- Rate-limit logins, password resets, OTP and other expensive endpoints. Log security events (login, permission denied, privilege changes) without secrets.
