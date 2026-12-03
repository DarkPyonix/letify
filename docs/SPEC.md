# Specification

> The current design of letify. Decisions only. Derivations and measurements live in the experiment pull requests, which each section links to when one exists.
>
> This file is the source of truth. Code follows it, and every test traces to a section here. See "How this project is built" in [CLAUDE.md](../CLAUDE.md).

## Declaration surface

> A declaration places three things and names no mechanism.

The public surface is four names: `Launcher`, `Env`, the `function` decorator it carries, and `session_cache`, which a declared body uses to keep a value for the length of its session. Everything else is reached through a provider object.

```python
import letify

let = letify.Launcher()
env = letify.Env()

colab = let.providers.colab_a

@let.function(device=colab.G4, host="remote", env=env)
def train(lr, bs):
    ...

train(lr=1e-4, bs=32)
```

The decorator takes `device`, `host`, `env`, `timeout` and `retries`. Any other argument is refused by Python as unexpected. `timeout` has no default: a deadline letify invented would end a two hour training run at whatever hour it guessed, which is letify deciding how long the user's own work is allowed to take. It takes no transport, no mode and no width: the three placements below settle where the work runs, and how much can run at once is the provider's inventory rather than a number on the declaration.

### The three placements <!-- id: the-three-placements -->

> `device` says where the accelerator is and `host` says where the host code runs. Both are said in the declaration and nowhere else.

`device` carries the provider, the account, the accelerator and how many of it one session takes, because those are one decision. `colab.G4` is such a value, and so is `lab.A100 * 2` for a run that trains across two cards. Core count and memory are not arguments: they arrive with the shape the provider registered, and a provider that offers several sizes registers them as separate shapes.

`host` is the CUDA word for the CPU side, paired with the device the declaration already placed. `"local"`, the default, keeps Python and the libraries in this process and forwards only CUDA calls. `"remote"` ships the declared function to the machine that holds the device.

`host` takes `letify.local`, `letify.remote` or `letify.distributed`, which are the three members of a string enum defined next to `Instance`. The enum class itself is not part of the public surface: two named values say everything a declaration needs, and a class at the top of the package was one more name to learn for the same two choices. Because the members are strings, `host="remote"` is the same value. An unrecognized value raises at declaration time with both options named.

An instance carries no placement of its own. `colab.G4` says which card, and only the declaration's `host` says where the host code runs, so there is one place to read to know where a function runs. How long a session lives is not a declaration argument either: it is the `keep_alive` block around the calls, described under Lifetime.

### Replicas <!-- id: distributed-placement -->

> `host=letify.distributed` runs the same body once per device in a `device` list, each replica knowing which one it is. It does not own the loop.

`device` takes a list only here, and each entry is an `Instance` as any other declaration's is, so
`[kaggle_a.T4, kaggle_b.T4]` is two replicas on two accounts and `[dept_gpu.Tesla_P100] * 2` is
refused, because two replicas of one instance would ask that account for twice its devices. A
single instance under this placement is one replica and is allowed, so a declaration does not have
to change to run on one runtime.

The body learns which replica it is from `letify.rank()`, 0 upward in the order the `device` list
names, and `letify.world_size()`, the number of replicas that started. Both raise outside a
distributed call rather than answering 0 and 1, because a body that reads them under
`host=letify.remote` has a bug the default would hide. The call returns a list of the replicas'
return values in rank order.

A replica that cannot start fails the call, as a single remote call's session failure does. A
replica that dies during the call is an infrastructure failure, so the call fails and may be
retried, and [Reducing between replicas](#distributed-reduce) says what the reduction does about a
replica that stops answering mid-round.

This placement does not own the training loop, which [`docs/INTENT.md`](INTENT.md) keeps as a
non-goal. letify starts the replicas, tells each one its rank, and reduces a tensor when the body
asks. The loop, the optimizer, how often to synchronize and what to checkpoint stay in the user's
code.

### Reducing between replicas <!-- id: distributed-reduce -->

> `letify.all_reduce(tensor, op=letify.mean)` replaces the tensor's contents with the reduction of
> every replica's, and the replicas send to each other rather than through the client.

`all_reduce` takes a CPU tensor or any array that carries its own dtype and shape, so there is no
dtype argument to get wrong, and it works in place and returns how many replicas were reduced. A
CUDA tensor is refused, naming `.cpu()`: the copy to host is needed for any transfer and doing it
silently would hide it from a reader counting costs.

`op` is a callable, not a name. `letify.mean` and `letify.sum` are provided, and any callable
taking the list of replicas' arrays and returning one array may be passed, which is how a weighted
or trimmed reduction is written without letify growing options for each. The arithmetic therefore
lives in the callable, so letify's own package still needs neither numpy nor torch; `letify.mean`
imports numpy on the runtime where the user's lock already has it, and says so if it does not.

The list `op` receives holds arrays of the same kind as the one passed in, ordered by rank, and the
one at the caller's own rank is that very object. A peer's bytes cross the link as the buffer the
array exposes and nothing else, and the receiving replica rebuilds them by copying its own array and
writing those bytes into the copy. letify therefore imports no array library, names no dtype on the
wire, and still hands the callable arrays of the kind a reader of it expects. An array that exposes
no buffer is refused, naming the type, because there is nothing to send, and a peer whose buffer is a
different length is refused naming both lengths, because replicas that disagree on the shape are not
reducing the same thing.

Rounds are numbered by the order of the `all_reduce` calls inside the body, so every
replica that is still running calls it the same number of times. A replica that misses a round is
therefore one that has stopped, not one that skipped a round and carried on, and letify does not
try to resynchronize a body that does the latter.

`timeout`, 60 s by default, bounds one round. `min_peers` says how many replicas a round needs:
`None`, the default, needs all of them, and a number proceeds with that many and reports how many
were reduced, which is the return value. A replica that misses a round is not an error, because
Kaggle ends a session at 12 hours, Colab reclaims and Elice preempts, so a replica disappearing is
the normal case rather than a fault. A round that cannot reach `min_peers` within `timeout` raises,
and that is an infrastructure failure the call may be retried on.

The replicas reduce between themselves. Each one punches to the others as
[Choosing a link](#choosing-a-link) describes, with the client passing the mappings between them
and carrying nothing else: it is the signalling broker, not a hop. This is claim N10, and it is a
claim because the network letify was designed on has an inbound cap near 0.25 MiB/s against
21 MiB/s outbound to a near runtime, so a reduction through the client would move `N` times the
parameters into the weak direction every round. A pair of replicas that cannot punch to each other
fails the reduction and says so; it does not fall back to the client, for the reason
[Link floor](#link-floor) gives.

A replica joins a round with two addresses for the listener it opened: the one its own interface
reports, and the one a STUN server says its NAT gives that port. The broker passes both to every
other joined replica, with a token the pair agrees a connection on and the time both start dialing,
which is what [TCP hole punching](#tcp-punch) already needs from the client when the client is one
of the two ends. A replica then tries the address its peer reported for itself first, because two
replicas on one machine or one network reach each other without a punch, and punches to the mapped
address when that connection is refused. The punch is the same `punch` call a strategy makes. The
replica that would have dialed anyway, the one that is not the leader, is the initiator, so the two
sides never both take that role whatever their ranks are.

The distributed placement is supported on a pair of runtimes that can reach each other, and nowhere
else. Two Kaggle runtimes cannot: measured on 2026-10-13, both NATs preserved the port and every TCP
SYN was dropped for 45 s, and a UDP punch on the same pair sent for 30 s each way without a datagram
arriving. letify therefore refuses such a pair rather than routing the reduction through the client
or a relay the user did not register, which is the decision `docs/INTENT.md` records against claim N10. A declaration naming
two runtimes that cannot connect fails, and the measurement to make before using a provider pair is
whether they punch at all.

Punching is between a pair, because one punched connection takes one local port on each side and
the two sides have to agree which pair that port belongs to. So a round of more than two replicas
whose members cannot reach each other directly is refused, naming the ranks that could not connect,
rather than punching a mesh letify has not measured. Two replicas is the case claim N9's boundary is
measured on, and more than two over direct addresses already works.

### How often to synchronize <!-- id: distributed-local-steps -->

> `letify.local_steps(param_bytes, step_seconds)` answers how many steps to take between
> reductions, from the link letify has already measured.

A reduction moves the parameters once, so it is worth it only when it is rare enough against the
step it interrupts. `local_steps` returns the smallest number of local steps for which
`param_bytes / (rate * steps)` is at most `share` of `step_seconds`, where `rate` is the measured
upload of the link the probe recorded and `share` is 0.25 by default. It is at least 1, and 1 means
the link is fast enough to reduce every step, which is what `DistributedDataParallel` does.

The two arguments are the two things letify cannot know: how large the parameters are and how long
a step takes. `rate` is the thing the user cannot know and letify already has. A runtime whose link
reports no rate raises rather than guessing, naming the probe, because a guess here is a guess
about the whole run's shape.

Worked from measurements already in this document, for 100 MB of parameters and a 0.2 s step, where a reduction takes 4.54 s at 21 MiB/s and 28.05 s at 3.4 MiB/s against the 0.05 s a quarter of the step allows: `local_steps` is 91 on the near Kaggle runtime and 561 on the far one. The number is therefore per runtime rather than per job, which is what letify can offer that a fixed hyperparameter cannot, and the six fold spread between those two is the size of what a fixed one gets wrong.

### The assembled loop <!-- id: distributed-loop -->

> `@let.distributed(...)` runs the local-steps-then-average loop for the user, which is the one
> loop letify owns. Every other scheme uses the reductions directly.

The declaration takes what letify cannot infer and nothing else:

| Argument | Is |
|---|---|
| `device` | the replica list, as [Replicas](#distributed-placement) describes |
| `model` | a callable the runtime calls to build the model |
| `data` | a callable taking `(rank, world_size)` and returning this replica's data |
| `inner` | a callable taking the parameters and returning the optimizer the local steps use |
| `outer` | the same, for the optimizer the average is applied with |
| `local_steps` | an integer, or `letify.auto` to ask [How often to synchronize](#distributed-local-steps) |
| `rounds` | how many times to run `local_steps` steps and then average |

`inner` and `outer` are callables rather than names, so a PyTorch optimizer class is passed
directly and `functools.partial` carries its hyperparameters. letify holds no list of optimizers
and so cannot be behind the one a user wants. The decorated function is one step, taking a batch
and the model and returning the loss, and the loop calls it.

A round runs `local_steps` steps with `inner`, then takes the pseudo-gradient, the parameters
before the round minus the parameters after it, reduces that across replicas with
`letify.all_reduce`, and applies it through `outer`. `local_steps=letify.auto` measures the first
steps of the first round to learn `step_seconds` and then asks `local_steps`, which is the only
thing this loop does that the user could not do as well in their own: the link's rate is letify's
to know, and the step time is cheap to measure once the loop is already here.

`local_steps=1` is an all-reduce every step, which is what `DistributedDataParallel` does, and is
right only on a link fast enough for it. The default asks rather than assuming, because the
measured range on free runtimes spans 3.4 to 21 MiB/s and the answer differs by a factor of six
across it.

This is one algorithm, not a framework. The loop returns the per-round losses, and the final
parameters are the model's on each replica, so a checkpoint is the user's to write from the body as
in any other call. A scheme this loop cannot express, anything that exchanges more than the
pseudo-gradient or that weights replicas differently, writes its own loop over
`letify.all_reduce`, which is the layer this one is built on.

### Invocation

> Calling a declared function runs it. Blocking behaviour is declared at the `def` site.

A declared function is called like any other. There is no second verb such as `.remote()`: a decorator that wraps a `def` and then needs another call to run it has moved the declaration out of the declaration.

A plain `def` blocks and returns its value. An `async def` returns a plain coroutine, so the standard library accepts it wherever a coroutine is expected.

A call takes the arguments the `def` declares and returns what the `def` returns. No argument value changes what a call means.

`Function.local()` runs the body in the calling process. It exists for testing a body with no provider; the preferred way to run locally is a `Local` provider, which keeps the production code path.

### Concurrency <!-- id: fan-out -->

> Many configurations run at once by calling the declared function concurrently. The inventory bounds how many run.

Running several configurations is repeated calls, one per configuration, inside `with let.keep_alive():` so the calls reuse warm sessions. Concurrent calls come from the language: `asyncio.gather` over calls to an `async def` declaration, or threads over a plain `def` one. letify adds no map call and no argument type for it.

Concurrent calls run as wide as the provider has devices for, and no wider. Nothing on the declaration bounds it, because a bound there would be a second statement of the same fact: the inventory already says how many cards exist, and a call that cannot reserve one waits for a call that holds one to finish, as described under Pooling.

A declaration taking two cards halves the width on a four card machine, which is arithmetic rather than policy. That is also why a width knob could not work: with `device=lab.A100 * 2`, a number that says how many runtimes may exist says nothing about how many cards they need.

## Provider model

> A provider object is one account on one kind of infrastructure. It registers the instances it offers, owns storage, opens the channel, and starts and stops the session.

```
Provider (abstract)
├── Local                 persistent
├── Modal                 persistent, reached through the Modal adapter
├── Kaggle                ephemeral, host="remote" only, account reached through a browser cookie
└── Shell                 ephemeral by default, reached through the connection pipeline
    ├── Colab             session created by the Colab CLI, rendezvous over colab exec
    ├── Tunnel            a machine behind NAT, reached through letify agent serve
    └── Elice             machine allocated through the Elice Cloud API, rendezvous over SSH to it
```

`Shell` is named for the shared ability, which is running a command on a remote machine, rather than for SSH, which is only its default transport.

A provider is built from one entry in the configuration file and reached by attribute on `let.providers`. Three attribute names there are reserved: `any` for a request that does not name a provider, `devices` for the registered accelerators of every provider, and `active` for the providers that currently hold a runtime.

### Provider properties

> Four class attributes set every behaviour that differs between providers, and none of them is a user-facing switch.

`persistence` says whether storage outlives a runtime.

`has_fast_path` says whether the machine is close enough for CUDA call forwarding to pay off. It does not gate the mode: a declaration that asks for forwarding over a long link gets a warning carrying the arithmetic and then runs.

`persistent_channel` says whether a worker process can be kept alive behind a pipe.

`needs_lease` says whether a session can outlive this process and keep billing.

`shares_filesystem` says whether the runtime sees this machine's file system, which only `Local` does. A call to such a provider keeps its paths as they are, as Data in place describes.

| Provider | Persistence | Fast path | Channel | Store backend |
|---|---|---|---|---|
| `Local` | persistent | yes | persistent | `filesystem` |
| `Modal` | persistent | no | persistent | `modal` |
| `Colab` | ephemeral | no | persistent, or one-shot by configuration | `gcs` |
| `Shell` | ephemeral, overridable | yes | persistent | `filesystem` |
| `Tunnel` | ephemeral, overridable | yes | persistent | `filesystem` |
| `Elice` | ephemeral | yes | persistent | `filesystem` |
| `Kaggle` | ephemeral | no | persistent, in one cell of the session the user registered | `filesystem` |

### User-Agent <!-- id: user-agent -->

> Every HTTP request letify sends carries `User-Agent: letify/<version>`, and nothing else is ever sent in its place.

- **One rule for every client.** The rule covers each request letify makes with `urllib` or `http.client`: the provider APIs (Kaggle, Colab, Elice), the blob backends (Drive, GCS), the signalling service, the release and installer downloads, and the UPnP requests of the port mapper. `<version>` is `letify.__version__`. `letify/useragent.py` builds the string, and no module writes its own copy.
- **The value is letify's own name.** letify does not send a browser User-Agent and does not imitate another client, whatever a service answers.
- **A runtime sends it too.** The worker takes the request headers from the machine that drives it and sends them unchanged, so the headers of every pull and push the driver builds already carry the User-Agent. The uv installer download in the bootstrap script carries it the same way.
- **Why.** Services refuse the Python default `Python-urllib/<version>`: Cloudflare's Browser Integrity Check answers it with error 1010 (the signalling service), astral.sh with 403 (the uv installer), and kaggle.com with 404 and an empty body since 2026-11-08.

### Kaggle <!-- id: kaggle-provider -->

> A Kaggle account is declared with two required credentials: the browser session cookie of a logged-in kaggle.com tab, and an API token. The cookie is kept to the interactive session alone; everything else goes through the official Kaggle CLI, authenticated by the token, with no cookie fallback. It opens no tunnel or port forward, so the kernel channel is its only link to a session, and that channel cannot carry a device stream, so it cannot serve `host="local"`.

**The credential boundary.** Each side does what the other cannot, and nothing crosses over:

| Credential | Does | Why it cannot be the other side |
|---|---|---|
| Cookie | Starts the interactive session (`GetOrCreateKernelSession`, `CommitAndRun`); creates the notebook that session runs on (`CreateKernelWithSettings`); mints the Jupyter proxy URL (Firebase, Firestore); ends the session (`CancelKernelSession`); proves itself live (`GetCurrentUser`) | Only the web session principal can mint the proxy token or start that kind of run; the internal endpoints that do either treat an API key as anonymous and answer empty |
| API token (official CLI) | Deletes the notebook a run created (`kernels delete`); reads the weekly quota (`quota`) | Neither needs the live session, so the CLI covers them and nothing calls the cookie-authenticated API for either, even as a fallback |

Creating the notebook stays on the cookie side rather than moving to `kernels init` / `kernels push`, and this is checked against the CLI's own documented `kernel-metadata.json` fields, not assumed: that file has no field for starting an interactive run, only `kernel_type: script` or `notebook`, and `kernels push` always triggers an immediate run to completion, the batch model "Kaggle session token chain" below describes. A kernel it creates is addressed by its `id`, the owner/slug pair, in every CLI command that takes one (`push`, `status`, `delete`); there is no CLI command that returns the numeric `kernelId` a freshly created kernel gets, which is what `CommitAndRun` needs to start the interactive run on it. Bridging the two would need one more cookie call outside the bundle above, so creation stays where the id it produces is already in the right shape, and only deletion, which the CLI reaches by the same owner/slug it already uses for everything else, moved.

Not opening a link is a decision of this project, not a rule of Kaggle's. Two sources bear on it, and they say different things. Kaggle staff answered a request for SSH access with "You can't run docker inside Kaggle. We also don't support port forwarding.", which is a statement that the feature does not exist, not that reaching it is forbidden. The Acceptable Use Policy of June 22, 2025 forbids using the Services "to disable, interfere with or circumvent any aspect of the Services" and lists "tools for circumvention/obfuscation" among abusive uses. Whether hole punching to a machine that offers no inbound port is circumvention is not written anywhere, so treating it as circumvention is this project's reading rather than Kaggle's rule. letify takes the cautious side because the cost of being wrong falls on the user's account. The session has outbound network, so a link dialled out from the session to the local process is possible in principle; letify does not open one, and `host="local"` is refused for the throughput reason in Placements a provider cannot serve, not because Kaggle forbids it.

- No keep-alive request is ever sent, and accounts are never rotated.
- **User-Agent.** Every request to Kaggle carries `User-Agent: letify/<version>`, as the section "User-Agent" requires. Since 2026-11-08 kaggle.com has answered the Python default `Python-urllib/<version>` with HTTP 404 and an empty body, which login checks and session starts reported as `could not be checked: HTTP 404`.
- The accelerators are `CPU`, `T4` and `TPU_V3_8`, a fixed list read without a network call. `T4` declares two GPU cards through `Instance.devices=2`, and requests `NVIDIA_TESLA_T4`. The name stays `T4` to preserve existing declarations: the card count belongs to the instance shape.
- `P100` is not offered. Kaggle retired the Tesla P100 on 2026-09-15 and switches a notebook that asks for it to T4x2, so a request for it is answered with a different card and a different card count. A declaration states where a function runs, so letify refuses the name rather than letting the substitution through: `kaggle_<alias>.P100` raises `UnknownInstance` naming the retirement date and `T4`. Two live accounts asking for `P100` both received two T4s, which is what the substitution looks like from here.
- The card the session got is checked, because a retirement is not the only way Kaggle answers with something else. Before the environment is built, the session reads `Model:` from each `/proc/driver/nvidia/gpus/*/information` and compares the names and the count against the instance: `T4` expects two cards whose model contains `T4`. A mismatch raises `InsufficientDevices` naming what was asked for and what arrived. `nvidia-smi` is not used because a Kaggle image does not have it on `PATH`. The check runs before the environment so a wrong card costs seconds rather than the minutes a sync takes. The check also asks whether the driver works, by loading `libcuda.so.1` with `ctypes` and calling `cuInit(0)`, and a non-zero result refuses the session the same way a wrong card does, naming the code. That is the call CUDA initialization makes, so it answers the question rather than a proxy for it: a live Kaggle session listed both T4s in `/proc` and had `/dev/nvidiactl`, and the first `.cuda()` still raised `Found no NVIDIA driver on your system` after 30 GB of shards had been sent. `torch.cuda.is_available()` would answer too and cannot be used, because the check runs before the environment is built and there is no torch in the session yet; `ctypes` is in the standard library and needs neither. An account that accepts whatever card it is given sets `any_accelerator = true`, and then the mismatch is one line on standard error instead.
- `TPU_V3_8` is a TPU instance, carried by `Instance.tpu` rather than `Instance.gpu`, and requests `TPU_V3_8` as the accelerator in `CommitAndRun`. With `host="remote"`, letify ships the whole function to the runtime. Using the TPU is the user's code's responsibility, with `torch-xla` or JAX in the user's own lock file; letify neither installs nor checks those TPU libraries. letify requests and reports the TPU, without making the user's code TPU-capable. Kaggle refuses `host="local"` for TPU instances as it does for every other Kaggle instance.
- When no account inventory is configured, the default inventory takes each discovered instance's device count, so the two-card `T4` shape can be reserved. An explicit account inventory keeps its configured counts and indices.
- **Two credentials, both required.** The cookie starts and ends the interactive session and mints its Jupyter proxy URL. The API token authenticates every official Kaggle CLI invocation through `KAGGLE_API_TOKEN` in the child environment, never process arguments, for notebook deletion and weekly quota. There is no cookie fallback. Login stores the cookie in `~/.letify/accounts/<alias>/cookie` and the verbatim token, including `KGAT_`, in `access_token` beside it, using owner-only files (0600) and an owner-only directory (0700). The CLI accepts no working file-based token form, so keeping the token out of the environment cannot be honoured. Its child process environment is the narrowest available scope and exposes less than the argument list. An account without `access_token` is refused with `ConfigError` naming the login command when it reaches a CLI-only path.
- **Token input and notebook owner.** `letify login kaggle <alias>` accepts `--key` or hidden input asking for the API token exactly as kaggle.com shows it, including `KGAT_`. It requires that prefix and a nonempty body with no whitespace; it does not strip or reformat the token. Length is not fixed because the measured 32-character body establishes a working token, not a universal length contract. A malformed token is refused with a message naming what to paste, before any cookie verification or file write. The token is not verified online at login. A renewal asks for each credential rather than reusing what is on disk, and a blank answer keeps the stored one. The two credentials expire on different clocks: the cookie is a thirty day web session and the token lasts until it is rotated, so renewing one must not demand the other. `letify login kaggle <alias> --replace` therefore prompts for the token and then the cookie, each saying that blank keeps what is stored, and writes only what was answered. A blank answer with nothing stored is refused, naming what to paste. Silently reusing a stored credential would make a renewal a no-op with no way to replace a credential that stopped working. Login retains `--username` or a username prompt and stores it in `username` beside the credentials with mode 0600. This is only the owner for `kernels delete -y <owner>/<slug>`, not an authentication credential. Explicit input avoids another authenticated lookup and does not mistake a cookie display name for an owner. The owner is not read from an authenticated call. Reading an existing `access_token` file strips leading and trailing whitespace, including a trailing newline, before CLI calls or reuse by login when `--key` is omitted. Explicit `--key` and prompted token input still reject whitespace rather than reformatting it, so adding an owner with `--username` does not require pasting the token again. The owner is a public Kaggle username, not a secret, and its file uses the same owner-only permissions as the account directory. Login refuses a missing or blank owner before cookie verification or any file write. Login also refuses an owner that is not a Kaggle username: one containing `@`, whitespace or `/`. An email address is the common mistake, and `kernels delete -y <email>/<slug>` names a notebook that does not exist, which Kaggle answers with 403. The refusal says `<value> looks like an email address; enter the Kaggle username shown in your profile URL kaggle.com/<username>`, and no fuller charset rule is imposed. Nothing is written until both credentials, the owner and cookie verification pass. Before any session starts or notebook is created, `open_channel` requires a readable, nonempty `username` file. An incomplete account is refused with `ConfigError` naming the login command, so a run cannot reach teardown without a notebook owner. A stored owner containing `@`, whitespace or `/` is refused the same way before any notebook is created, with the command that fixes it: `letify login kaggle <alias> --replace --username <username>`, where blank answers keep the stored cookie and token.
- **The cookie carries an ``exp`` claim, but that claim is not proof the cookie still works.** The `CLIENT-TOKEN` cookie is an `alg:none` JWT whose `exp` claim was thirty days after the login that minted it, in every case observed. But a live account has been seen with over nine days left on that claim while every internal call, including the plain `users.UsersService/GetCurrentUser` read, answered as a refused, anonymous session: Kaggle invalidates a cookie server side, for reasons this project has not pinned down, without the claim changing to say so. So `exp` is useful for exactly one direction: a cookie past its `exp` is certainly dead. It says nothing about a cookie before its `exp`, which may be live or may already be refused.
  - **Two checks, for two costs.** An offline check reads only the claim, costs no network call, and is what `letify providers` shows as the account's `exp claim says N days left (not checked live; see letify usage)`, or `EXPIRED` once `exp` has passed. An online check additionally calls `GetCurrentUser`, the same call the login proved the cookie with, and is made once per session start (`open_channel`) and once per `letify usage` read, each result trusted for sixty seconds so starting several runtimes together costs one round trip rather than one per runtime. A run whose cookie fails either check is refused with `ConfigError`: missing or past `exp` says exactly that; refused online says "the Kaggle cookie has not expired, but Kaggle no longer accepts it", which is the one fact that check establishes, never a guess at why. A run is also refused when fewer than one hour is left on the `exp` claim, since starting a session the claim says the cookie cannot outlive risks it dying mid run with no way to tell that apart from any other lost runtime; this offline guard and the online check both have to pass.
  - **A refused session can answer HTTP 400 with an empty body.** When the `XSRF-TOKEN` cookie in the stored cookie is no longer the one Kaggle issued for the session, `GetCurrentUser` answers HTTP 400, 401 or 403 instead of an empty account. The online check treats those three statuses as Kaggle refusing the cookie and reports `the Kaggle cookie was refused (HTTP <status>)` with the instruction to log in again. Any other HTTP status, such as 500, and any transport failure is not an answer about the cookie: the check reports `the Kaggle cookie could not be checked: HTTP <status>` or the exception class name, and the run fails as an infrastructure failure rather than as a bad cookie.
  - The online check is not made on every call into a running session, only at the two points above, so it is not the cost of every request a declared function makes.
- Everything after that registration is what every other provider does: the session builds the declared environment with `uv sync`, enters a workspace root, transfers files and checks the worker's interpreter. Kaggle gets no exemption from any of it.

#### Kaggle Jupyter Server session <!-- id: kaggle-session -->

> A declared function runs on a Kaggle Jupyter Server session letify starts from the account's cookie, on one worker kept alive inside a single kernel cell whose frames travel as base64 lines.

letify starts the session itself, on a notebook created fresh for that run alone, through the token chain in the "Kaggle session token chain" section below. It gets back a routed proxy URL, whose token rides in the URL path because the proxy rejects a token sent only as a header. Since letify starts the run, it also ends it: `stop` cancels the run to release the accelerator quota it holds, and then deletes the notebook. `create_session` still does nothing and `needs_lease` is false, because the session is started lazily in `open_channel`.

The URL is split into the server base, the URL without its query string, and the token, the `token` query parameter when present. A routed proxy URL carries no query, so the token is in the path and every REST request goes to `<base>/api/...` with no `token` query and no `Authorization` header, through the standard library HTTP client. The full URL and the token never appear in a message, a log or a command line; a message names only the host.

1. **Start.** `open_channel` reads the account's cookie, refusing the run with a `ConfigError` when it is missing, past its `exp`, or within one hour of it. It creates a fresh notebook for this run (see "Kaggle session token chain" below), started with the session's internet access enabled (`compute.internet.isEnabled` in `CommitAndRun`), because the environment step downloads from PyPI and the uv installer from astral.sh; Kaggle grants that access only to a phone-verified account, and a run it refuses fails with Kaggle's own error. It runs the token chain to get the routed URL, waits for `<base>/api/status` to answer, then creates one kernel with `POST <base>/api/kernels` and body `{"name": "python3"}` and keeps its id for the runtime. `stop` deletes the kernel with `DELETE <base>/api/kernels/<id>`, cancels the run, then deletes the notebook through the official CLI only. All three are best effort, and a notebook neither delete reaches is reported with a warning naming the notebook, never the cookie, so it can be deleted by hand on kaggle.com.
2. **The worker.** The session carries one worker for the life of the runtime, not one program per request. The Kaggle adapter, `letify/providers/kaggle_adapter.py`, is a bridge process started by `uv run --no-project --python 3.13 --with "jupyter-kernel-client<1" python -P`, and it receives the URL and the kernel id in the environment variables `LETIFY_JUPYTER_URL` and `LETIFY_KERNEL_ID`. It executes one cell in that kernel which runs until the runtime ends, and that cell carries a shim rather than the bootstrap stub of Channels. A kernel answers `input()` and nothing else: the cell's `sys.stdin` is a `TextIOWrapper` whose `buffer` reads empty instead of raising `input_request`, so a worker reading binary from standard input would read nothing at all. The shim therefore reads base64 lines with `input()`, decodes each one, and writes the bytes into a pipe the worker reads as its standard input, with the worker's own standard output going back out as `stream` messages. A line that does not decode is reported on standard error as `the letify shim could not decode a line of <length> characters` before the shim stops, because a line truncated in transit otherwise ends the shim silently, closes the worker's standard input, and leaves the worker compiling whatever arrived. The client writes at most 36 KiB of bytes per line, so no line exceeds 48 KiB of base64 and the worker source crosses as several lines rather than as one reply of 145 KiB; this is the limit Channels already states for a Modal sandbox, for the same reason. The bridge moves the lines on two threads, one per kernel channel, and never on one: what it reads on its standard input one thread hands to the cell by answering `input_request`, and every `stream` message the cell writes the other thread copies to its standard output. One thread is required rather than a convenience. Answering an `input_request` from the same loop that reads the cell's output blocks that loop in a standard-input read, and while it blocks no `stream` message is delivered. The worker announces itself with a `stream` message, so a single-loop bridge holds that hello behind an `input_request` the channel does not answer until it has seen the hello, which is a deadlock, and the same deadlock returns on every large response, where the cell reads the next request while the worker is still writing output. The letify process never imports `jupyter_kernel_client`.

   The channel is a `FramedChannel` with `text_frames` set, so the worker writes each frame as a base64 line, as the Modal sandbox already does for the same reason: a kernel's `stream` messages carry text, not bytes. `persistent_channel` is therefore true, which is what gives Kaggle an object table, a blob table that keeps a large argument across calls, and the option of `host="local"` if a link ever makes it worth using. The bridge's standard input is an unbuffered pipe, and a blocking write into a full pipe returns short when a signal arrives while it waits, as `SIGCHLD` does when a process with a handler for it, such as one where PyTorch has forked data loader workers, sees an earlier worker exit. So the channel writes each base64 line until every byte of it is in the pipe, and counts the piece as sent only then.

   Two behaviours of the kernel protocol are what make one cell enough, and both are verified rather than assumed: a `stream` message reaches the client while the cell is still running, and a cell blocked on input raises `input_request` as many times as it reads. Base64 over the kernel is asymmetric, measured on the live proxy from Seoul: upstream, into the cell over `input_request`, reaches about 9 MiB/s for a 16 MiB frame; downstream, out of the cell over `stream`, is about 1.5 MiB/s and linear, because every byte becomes a base64 `stream` message and iopub is the slower, rate-limited path. The measurements are in the pull request for branch `feat/kaggle-runtime-cookie`.
3. **Failure.** The bridge exiting is the worker dying, so every blocked read ends as a lost channel does, with the bridge's standard error as the detail. The provider then reads `<base>/api/status` once. When that read answers 200 the session is alive and the worker is not, so `RuntimeFailure` is raised with the bridge's standard error. Otherwise `KaggleSessionEnded` is raised. It is a `RuntimeLost`, and its message does not state that the session ended, because letify cannot tell an ended session from one that failed to start: the proxy answers 404 for both, and for a session id that never existed. The message says the session did not answer, names the causes it could be (20 minutes idle, the 12 hour limit, or a failure to start) and tells the user to run the function again. A session Kaggle ends mid call is therefore reported as the lost runtime it is, rather than as the call's own failure. A worker that letify's own startup watchdog killed, because it did not say hello within the startup timeout, is reported as that, naming the timeout, with the bridge's standard error attached: the death is letify's doing, not the session's, and the report must not read as a crash inside an answering session.
4. **An SSH link over the kernel.** The kernel bridge is how letify reaches the machine, not how it has to carry the session. The rendezvous program prints its answer, and the worker's `eval` returns what the source left in `__letify_value__` rather than what it printed, so the bridge runs the program with its standard output captured into that name. Without that the answer leaves as a `STDOUT` frame and the punch reports that the remote half gave no answer, which is what a live session did. Measured on the live proxy from Seoul it is asymmetric and slow: about 9 MiB/s into the cell and about 1.5 MiB/s out of it, because every byte out becomes a base64 `stream` message on the rate limited iopub path. A Kaggle session has internet access, so the same rendezvous Colab uses works here: the bridge runs one standard library Python program on the machine, that program starts an SSH server and reports its punched endpoint, and from then on the session rides SSH over a punched TCP connection like any other. The worker carries the kernel's `LD_LIBRARY_PATH`, read through the bridge before the link is built and set in the SSH command's environment rather than afterwards, because the loader reads it when the process starts. Without it a GPU session has its cards, its `/dev/nvidia*` nodes and a `libcuda.so.1` at `/usr/local/nvidia/lib64` that `ldconfig` does not list, so nothing can load the driver and `torch` reports `Found no NVIDIA driver on your system`. The kernel finds it through that variable and a worker started over SSH does not inherit it, which is a fault the kernel bridge never had and the punched link introduced. The link logs in with the key the rendezvous authorized, `~/.ssh/id_letify`, as `root` unless the account's `user` says otherwise. It pins the host key under `letify-<alias>-<runtime>` rather than `letify-<alias>`, because every Kaggle run is a new machine whose `ssh-keygen -A` makes new host keys, so one alias for the account would fail every session after the first with `REMOTE HOST IDENTIFICATION HAS CHANGED`. Pinning per runtime still refuses a key that changes inside one session, which is what the check is for. Without both the SSH command offers no identity and names this machine's own user, so the VM closes the connection during the banner exchange and the session loses a link that had already passed its probe.

   So the bridge is opened first, because the rendezvous needs it, and then the strategies of [Choosing a link](#choosing-a-link) are raced over it. Forward SSH is skipped, because a Kaggle session has no address the user's machine can reach. When a link is chosen the session's channel is a worker started over it and the bridge is kept only to tear the session down; when none is, the bridge is the channel exactly as before, which is what every Kaggle session did until now. Nothing about the session's lifecycle changes: the notebook, the run and the kernel are created and deleted the same way.

   Measured from Seoul on a CPU session, placing 64 MiB: 2.5 MiB/s over the bridge. The link is what the probe reports, and the floor applies to it as it does everywhere, so a Kaggle account on a network that cannot punch keeps the bridge rather than a link that would be slower than it.

5. **A letify-link session over the kernel.** `link = "letify-link"`, or no `link` key, on a Kaggle account carries the worker channel over a letify-link session instead of the SSH link of item 4. The bridge's `eval` is the command channel that bootstraps it, with a mailbox and a punch lead sized from the measured round trip, and the kernel's `LD_LIBRARY_PATH` applies to the shim's workers. A failure raises and does not fall back to the bridge. [Sidecar interface](#link-sidecar) item 8 states the rules.

5. **Files.** `put_file`, `get_file` and `pack_dir` are worker requests, so they travel as frames like every other provider's do. The Jupyter contents API is not used for them: it was only ever the substitute a one-shot channel needed, because a channel with no worker has nobody to ask.
5. **Environment.** The session builds the environment like any other runtime: uv is installed, and `uv sync` runs with this process's Python minor version, so the interpreter check compares like with like. The default workspace root is `/kaggle/letify`, not a path under `/kaggle/working`. `/kaggle/working` is the notebook's output directory and Kaggle gives it its own 19.5 GB device against a 20 GB output limit, while `/kaggle` itself is the overlay the image lives on, with 1069.9 GB free of 8156.9 GB, measured on a live session as root. A venv and the call's data blobs are not the notebook's output, so putting them there spends the output limit and caps a call's data at what is left of 19.5 GB: a 26 GB dataset does not fit, and on the overlay it does. `/kaggle/letify` is chosen over `/tmp`, which is the same overlay and equally free, because a hard coded path under `/tmp` is world-writable on a machine that is not single tenant and the rest of letify does not write there. `/kaggle/temp` does not exist on the image. Nothing letify writes on a Kaggle VM has to outlive the session, because the notebook is deleted when the run ends and an environment archive is published to a volume rather than left on the machine. An account that wants another path sets `workspace`.

No request is sent to keep the session alive. A session that Kaggle ends for being idle stays ended.

#### Kaggle session token chain <!-- id: kaggle-session-token-chain -->

> letify turns the account's cookie into a live routed Jupyter proxy URL, because only the web session principal can mint that token. Creating the notebook needs that same live principal, so it stays on the cookie too; only deleting the notebook afterward moves to the official CLI.

letify creates one notebook per run, with `CreateKernelWithSettings`, and never reuses one from an earlier run: a kept id on disk is what let a notebook deleted on kaggle.com wedge an account, since a deleted notebook still answers `GetKernel` and the kept id could not be checked ahead of time. A fresh notebook has no such history, so a start Kaggle refuses on it is raised as is, without a retry. `CreateKernelWithSettings` returns the notebook's id and `currentUrlSlug`, confirmed on the live account. The id runs the session and the slug addresses the notebook for CLI deletion. A missing slug in an unexpected response still causes a best-effort cleanup warning.

**Finding the notebooks letify owns.** letify records every notebook it creates, one `<username>/<slug>` ref per line in `~/.letify/accounts/<alias>/notebooks`, written when the notebook is created and removed when it is deleted. The record is what identifies them, not their title: `CreateKernelWithSettings` is sent `title` as `letify runtime` and Kaggle names the notebook `notebook<hex>` of its own anyway, confirmed on a live account, so a title filter would find nothing. The record outlives the process, which is the case it exists for.

`Kaggle.sessions()` returns the recorded refs that the account still has, checked against the official CLI, `kaggle kernels list --mine --csv`, authenticated by the account's API token in `KAGGLE_API_TOKEN` and never by the cookie, which keeps the boundary this section states. A ref the record names and the account no longer has was deleted elsewhere, and is dropped from the record rather than reported. This matters because a process that dies before `stop` leaves its notebook and its run behind, and that notebook holds weekly accelerator quota with nothing pointing at it: `letify sessions` is how it is found and `kaggle kernels delete` how it is removed. Discovery needs the API token and uv, and the listing is empty rather than failing when either is missing, when the command exits non-zero, or when its output does not parse, because reading what exists must not fail a command that is asking what exists. A notebook created before letify kept this record is not in it and so is not reported.

Whether an account can be asked at all is the provider's own answer, `discovers_sessions`, rather than the launcher naming a provider kind. `colab`, `kaggle` and `shell` answer yes, the last as [Workers on a shell host](#shell-workers) describes. `tunnel` and `elice` answer no, because reaching their machine runs the connection pipeline or allocates a machine, and listing must do neither; every other kind reports that discovery is not supported, which is what `letify sessions` prints for it.

**Not making sessions faster than Kaggle allows.** Creating and ending interactive sessions in quick succession makes Kaggle refuse the next run, and nothing letify does recovers it except waiting. The refusal has no message: `CommitAndRun` answers without a `kernelRunId`, which letify reports as `Kaggle did not start a session run`.

So the record notes when each notebook was created, as a third tab separated field after the ref and the pid, and `open_channel` waits out the remainder of `min_session_interval_s` since the newest recorded creation on that account before it creates another. It waits rather than refusing, saying `letify: <alias>: waiting <seconds> s before another session, because Kaggle refuses one made too soon after the last`, because the cost of waiting too long is patience and the cost of waiting too little is an account that refuses every run for an unknown time.

The wait is re-read after it ends rather than computed once, because another process on the same
account may create a session while this one waits, which moves the newest creation forward. letify
therefore waits again for the new remainder, up to a total of four times the interval, and then
creates the session anyway so that a record left by a process that died cannot block an account
forever.

The default is 120 seconds and it is a guess, not a measurement. What is measured is one refusal: two sessions created at 01:52, the process interrupted at 01:56, another session created at 01:57 and refused at 02:01, so a one minute gap is known to be too short and no upper bound is known. An account sets `min_session_interval_s` to any value, and 0 turns the wait off.

Separately, and without needing a threshold at all, a refusal says how long ago the previous session on that account was created, so a reader can tell this cause from any other: `Kaggle did not start a session run. The previous session on this account was created <seconds> s ago, and Kaggle refuses a run made too soon after the last`. A refusal with no previous session recorded says only the first sentence.

**Stopping what a dead process left behind.** `letify stop --orphans` deletes the notebooks a provider reports through `sessions()` whose creating process is gone, and nothing else. It exists because finding an orphan is not enough: a process killed before `stop` runs skips all three of its steps, and the notebook it leaves holds weekly accelerator quota and a GPU slot, with its run id gone so `cancel_run` cannot reach it. Deleting the notebook removes its session with it, which is the way in without the id.

The record therefore notes the process as well as the ref, `<username>/<slug>` and the pid separated by a tab, so a notebook a live process is still using is never deleted. A ref whose pid is still running on this machine is reported as in use and skipped. A ref with no pid, written by a letify older than this, cannot be checked and counts as an orphan, because the record is per machine and an older letify is not running.

`letify stop` with no `--orphans` deletes nothing and says why rather than only that: a session whose
creating process is still running ends when that process ends, because taking the session from under
it leaves it calling a runtime that is gone. So the line names the way out, `send SIGTERM to the
process that started it, which letify handles by closing its sessions`, and then what `--orphans` is
for. A bare `stop` otherwise reads as ending everything. The command lists what it will delete and asks before deleting, `-y` answers yes, and `--alias` limits it to one account. Each ref is deleted with the same CLI call `stop` uses and dropped from the record only when the delete succeeds, so a failure leaves the ref to be tried again rather than losing track of it. The exit status is 1 when any delete failed.

**Deleting the notebook, through the CLI only.** `stop` deletes the notebook with the official CLI, `kaggle kernels delete -y <username>/<slug>`, authenticated by the account's API token in `KAGGLE_API_TOKEN`; deletion of a notebook created for a cookie-authenticated interactive session is confirmed on the live account. The cookie is never asked, not even as a fallback, because deleting a notebook is not part of running or ending the interactive session. The call never fails the runtime, because the accelerator quota is already released by cancelling the run before it is tried. When it cannot run at all, for want of a token, of uv, or of the slug Kaggle did not return, or when the command itself fails, `stop` prints one warning line naming the notebook by its slug or id, never its cookie, so the user can delete it by hand on kaggle.com. When the command ran and failed, the warning also carries the first nonblank line of the CLI's standard error, which holds the HTTP status and Kaggle's reason, for example `403 Client Error: Forbidden for url: .../DeleteKernel`, and when that line contains `403` it adds that Kaggle refused the notebook `<owner>/<slug>`, that the owner must be the Kaggle username and not an email, and the fix command `letify login kaggle <alias> --replace --username <username>`. The cause measured on 2026-11-08 on account `kaggle_60` was the stored owner being the owner's email address: `kaggle kernels delete`, `status` and `pull` answered 403 while `kernels list --mine` succeeded with the same token, and deleting the same three notebooks with the Kaggle username succeeded with that token. The chain that starts the session, all on `https://www.kaggle.com/api/i/`, authenticated by the cookie:

1. `GetOrCreateKernelSession {kernelId}` reads the notebook's draft sequence.
2. `CommitAndRun` commits a trivial notebook body and starts the interactive session, returning the run id. This is what the editor's Run does. `CreateKernelSession` on an empty notebook wedges it, so `CommitAndRun` is the call that reliably starts a session letify controls. Empty compute is a CPU session; an accelerator name (`NVIDIA_TESLA_T4`) asks for that card.
3. `GetFirebaseConfig` and `GetFirebaseAuthToken` mint a Firebase custom token, exchanged at `identitytoolkit.googleapis.com` for an id token. An empty custom token means the cookie is not a live principal, which is a `ConfigError`.
4. `UpdateUserKernelFirestoreAuth {firebaseIdToken, kernelRunId}` registers the run's Firestore auth and returns a web tier session id.
5. The Firestore document `sessions/<web tier id>/data/JupyterURL`, read with the id token, holds the proxy URL. letify extracts the token and builds `https://kkb-production.jupyter-proxy.kaggle.net/k/<run id>/<token>/proxy`, polling until the document appears because a session takes a little while to publish it.

No session URL is ever registered by hand, and none of this chain accepts an API key: the internal endpoints treat one as anonymous and answer empty, so starting a session and minting its proxy URL stay on the cookie regardless of whether the account also has a token.

The official Kaggle CLI (`kaggle`, run through `uv tool run --with six --from kaggle kaggle ...` with the account's verbatim token in `KAGGLE_API_TOKEN`; `six` is added because release 2.2.5 still imports it in `kaggle/models/upload_file.py` but no longer declares it, so every command failed with `ModuleNotFoundError: No module named 'six'` and no notebook was deleted) is a different, slug-keyed surface built around batch kernel runs: `kernels push` commits and runs a kernel to completion and is not the interactive session this provider needs, `kernels init`, `status`, `logs` and `output` belong to that same batch model, and there is no CLI command to start or cancel an interactive session. `kernels init` was found to itself require the account to already be authenticated to the CLI before it will even write a local `kernel-metadata.json` template, which is why that file's documented fields, checked against the CLI's own docs rather than run live, are what settles that `kernels push` has no interactive mode, not an assumption. `kernels delete` is the only way the notebook is deleted, and `quota` is the only way usage is read; neither ever falls back to a cookie call, per the boundary table above.

An internal call that fails raises `RuntimeFailure` naming the endpoint, the HTTP status and the `message` of Kaggle's reply when it carries one, so a refused start says what Kaggle refused. The cookie never appears in the error.

The accelerators letify offers are the fixed set `discover` returns, `CPU` and `T4` and the `TPU_V3_8`, all of which the web app lets a session start with. No call is made to list them, because Kaggle assigns the card the session gets.

`Shell` and its subclasses default to ephemeral because a machine's disk policy is not knowable in advance. Assuming ephemeral costs time, since letify rebuilds the environment each runtime and the work still succeeds; assuming persistent fails outright when the disk turns out to be wiped. A configuration entry overrides it with `persistent = true`.

### Provider session discovery <!-- id: provider-session-discovery -->

> `letify sessions` lists what an account already holds, and `letify stop` ends what a dead process left behind, for every provider that can be asked.

Whether a provider can be asked is its own answer, `discovers_sessions`. `sessions()` returns one readable line per session, `orphans()` returns the refs of those whose owner is gone, and `stop_orphan(ref)` ends one and reports whether it is gone. Kaggle and Colab answer through their accounts, as their sections describe. A provider that cannot be asked prints `session discovery is not supported`.

#### Workers on a shell host <!-- id: shell-workers -->

> A `Shell` machine answers by listing the letify workers running on it, because the machine has no account to ask.

1. **The worker records itself.** After the environment is built and the worker has moved to the project interpreter, the client sends the op `register` with the workspace root, the runtime name, the pool key and its own host name and pid. The worker writes `<workspace root>/.letify/workers/<worker pid>.json` and removes it when it ends, including when it ends through the lease or `SIGTERM`. The directory has mode 0700 and the file mode 0600, and the file is replaced whole so a reader never sees half of it.
2. **The record.** `pid`, `proc_start` (the process start time in clock ticks since boot, field 22 of `/proc/<pid>/stat`, or null where `/proc` is missing), `started` (UTC, ISO 8601), `runtime`, `key`, `devices` (the worker's `CUDA_VISIBLE_DEVICES`, or null when unset), `owner` (`host` and `pid` of the local process that opened the session), `run` (the run id of the call being served, or null) and `lease_deadline` (Unix seconds on the host, rewritten at each lease renewal, or null when no lease is armed). `run` is set when the second door opens and cleared when the call ends. A provider whose class sets `records_workers` to false writes no record. That is every provider but `Shell` and its subclasses reached over a persistent channel.
3. **Listing.** `Shell.sessions()` runs one program on the host over the account's link. It reads the records, drops each whose pid is not a live worker and deletes that file, and prints the rest. A pid is a live worker when a process with that pid runs and its start time equals `proc_start`, which keeps a reused pid from reading as a worker; with no `proc_start` in the record, when the pid answers signal 0. Each line reads `pid <pid>  gpu <indices or none>  started <time>  runtime <name>  key <key>  run <id or none>  owner <host>:<pid> <alive|gone|remote>`. An unreachable host raises, as every other command on the account does, rather than listing nothing.
4. **Owner state.** `alive` and `gone` are judged only for an owner whose host is this machine's host name: `gone` when that pid does not run. An owner on another host is `remote` and is never judged, because its liveness cannot be read from here.
5. **Orphans.** A worker is an orphan when its `lease_deadline` has passed on the host, or when its owner is `gone` and no call is running (`run` is null). A worker whose owner is `gone` while a call runs and whose lease is in the future is not an orphan: it can be taken over, see [Taking over a running call](#run-takeover), and stopping it would end a training run that can still be saved. `letify stop --orphans` never touches a worker whose owner is `alive` or `remote` unless its lease has passed.
6. **Stopping one.** `Shell.stop_orphan(pid)` and `letify stop --alias <alias> --worker <pid>` run one program on the host that reads the record for that pid, refuses a pid with no record or no live worker, sends `SIGTERM`, waits up to 30 s (`STOP_GRACE_S`) for the worker to end, then sends `SIGKILL`, and answers whether the pid is gone. A pid with no record is refused, so the command cannot end a process that is not a letify worker. `--worker` stops what is named whatever its owner state, so it asks for confirmation unless `-y` is given.
7. **Colab keeps its own answers.** `Colab` inherits `Shell` for its link, but sets `records_workers` to false and lists, orphans and stops through its CLI as before.

### Remaining usage

> Every provider is asked what is left on its account, reads the answer from the service itself, and says why when it cannot.

`Provider.usage()` returns a `Usage` record with these fields:

| Field | Means |
|---|---|
| `alias`, `kind` | The account and its provider kind |
| `unit` | What the account is metered in: `compute units`, `KRW`, `USD` or `GPU hours` |
| `source` | Where the figure came from, or why there is none |
| `remaining` | How much is left, in `unit` |
| `used`, `limit` | How much of the current allowance is spent, and the allowance, when the service states them |
| `rate_per_hour` | What is running now costs per hour, in `unit` |
| `resets_at` | When the allowance renews, as Unix seconds, when it renews on a schedule |
| `unmetered` | True when there is no quota at all |
| `as_of` | When the figure was read, as Unix seconds |
| `note` | Why a figure is missing, in one line |
| `resources` | Further allowances on the same account, such as Kaggle's TPU hours beside its GPU hours. A list of records with `name`, `unit`, `remaining`, `used`, `limit` and `resets_at`, empty when there are none |

Every field except `alias`, `kind`, `unit` and `source` may be `None`. A provider that cannot be read returns a record with `remaining` set to `None` and the reason in `note`. It does not raise.

Each provider reads its own service. Every call is read-only: none creates a runtime, a sandbox or a session.

| Provider | Unit | Remaining comes from |
|---|---|---|
| `Colab` | compute units | `GET https://colab.research.google.com/tun/m/ccu-info?authuser=0`, the call the Colab web page makes. `remaining` is `currentBalance` and `rate_per_hour` is `consumptionRateHourly`. The OAuth token is the Colab CLI's `.config/colab-cli/token.json` in the account directory. An expired token is refreshed in memory at its `token_uri` and the file is not rewritten |
| `Elice` | KRW | `GET <billing_endpoint>/stats` with the account's bearer token and, when `organization` is set, the `x-elice-org-name-short` header. `remaining` is `total_credit_remaining_amount`, sent as a number or as `"<amount> <currency>"`. `rate_per_hour` prices the live allocations against the zone price list. `billing_endpoint` is the Elice billing API base URL. The public portal assets do not carry it, so it has no default: `letify login elice` records it from `--billing-endpoint` or the prompt, and without it `note` says so |
| `Modal` | USD | The Modal adapter op `billing_summary`, which calls `modal.Workspace.billing.summary()` for the current month. `used` is the month's metered cost and `limit` is the monthly credit, `monthly_credit` in the entry or 30 USD, the Starter plan credit. `remaining` is `limit - used`, not below 0. `resets_at` is 00:00 UTC on the first of next month |
| `Kaggle` | GPU hours | `quota --format json` returns a JSON list of records with `resource` (`GPU` or `TPU`), `used`, `remaining`, `total` as nonnegative finite hour strings ending in `h`, and `refreshAt` as an ISO 8601 timestamp. GPU `remaining`, `used` and `limit` come directly from `remaining`, `used` and `total`, with no fixed weekly allowance; the measured account has 60 GPU hours. TPU hours also populate `resources` and the note. A naive `refreshAt` has no established timezone, so `resets_at` stays `None` rather than inventing Unix seconds. Malformed JSON, an unexpected schema or a failed CLI call reports unknown quota with a note, without raising or falling back to the cookie |
| `Local` | hours | unmetered: this machine bills nobody |
| `Shell`, `Tunnel` | hours | unmetered: a machine reached by SSH has no quota and no account behind it |

A configured command replaces the provider's own reading:

```toml
[colab_a]
kind = "colab"
usage_command = "my-colab-units"   # prints the remaining amount
usage_unit = "compute units"
usage_limit = 100.0
```

The last number in the command's output is read as the remaining amount. The command runs only when usage is asked for, never during a call.

`usage_limit` without `usage_command` is the plan allowance for the provider's own reading. It fills `limit` only when the service did not state one, and `used` becomes `limit - remaining`, not below 0. Colab reports a balance and no allowance, so this is how a Colab row gets a percentage.

`Launcher.usage()` asks every provider at once, one thread each, and waits at most `usage_timeout` seconds per provider, 20 by default. A provider that has not answered by then, or that raised, gets a row with `remaining` set to `None` and the reason in `note`. The other rows are unaffected.

`letify usage` prints one block per declared provider, and `letify usage <alias>` one provider. A provider whose optional dependency or setting is missing is reported as unavailable rather than skipped, so the output always lists every alias. `letify usage --json` prints the records unformatted.

Amounts are formatted by unit:

| Unit | Printed as |
|---|---|
| `KRW` | `12,345 KRW`, whole won with thousands separators |
| `USD` | `$29.50` |
| `compute units` | `99.93 compute units`, two decimals |
| a unit ending in `hours`, such as `GPU hours` | `12.5 GPU hours`, one decimal |
| any other | the number as given, then the unit |

A block is a header line, `<alias>  <kind>`, followed by lines indented by 2 spaces:

```
colab_a  colab
  [████████████████░░░░░░░░░░░░░░░░░░░░░░░░] 40% used
  60.00 compute units left of 100.00
  1.96 compute units/hour running now, about 1 d 6 h at this rate

kaggle  kaggle
  [████████████████████████░░░░░░░░░░░░░░░░] 60% used
  12.0 GPU hours left of 30.0
  resets in 4 d 6 h (2026-09-18 12:00 UTC)
  TPU [████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 10% used
      18.0 TPU hours left of 20.0

lab  shell
  no quota, unmetered
```

| Line | Printed when | Content |
|---|---|---|
| Gauge | `limit` is known and above 0 | `[<filled><empty>] <p>% used`, where `p` is `used / limit` rounded to a whole percent, with `used` taken as `limit - remaining` when the service did not state it |
| Amount | `remaining` is known | `<remaining> left`, then ` of <limit>` when the limit is known. With no limit the line ends `, limit unknown` and no gauge or percentage is printed |
| Reset | `resets_at` is known | `resets in <relative> (<YYYY-MM-DD HH:MM UTC>)`, or `reset due (<date>)` once the time has passed |
| Rate | `rate_per_hour` is known | `<rate>/hour running now`, then `, about <relative> at this rate` when the rate is above 0 and `remaining` is known |
| No quota | `unmetered` is true | `no quota, unmetered`, and no other line |
| Not reported | neither `remaining` nor `rate_per_hour` is known | `not reported` |
| Note | `note` is set | the note |
| Unavailable | the provider could not be built | `unavailable: <reason>` |

A relative time uses the two largest units of days, hours and minutes, as `4 d 6 h`, `3 h 12 min` or `45 min`. Each record in `resources` prints its own gauge, amount and reset lines under the account's lines. Its gauge line starts with its `name` and its other lines are indented to the gauge's bracket.

The gauge is 16 to 40 cells wide. Its width is the terminal width from `shutil.get_terminal_size`, minus the 2 space indent, the 2 brackets and 10 columns for the percentage text, then clamped to that range. A further allowance's gauge is also shorter by its name and a space, with the same 16 cell minimum, so a narrow terminal still gets a 16 cell gauge. A filled cell is `█` and an empty cell is `░` when the standard output encoding is UTF-8. Otherwise they are `#` and `-`.

Colour is added only when standard output is a terminal and the `NO_COLOR` environment variable is unset or empty. The gauge and its percentage are green while more than 50% of the allowance remains, yellow from 20% to 50%, and red below 20%. The header's alias is bold. Without colour no escape sequence is written.

### Elice machines <!-- id: elice-machines -->

> letify finds, creates, starts and stops an Elice Cloud Infrastructure virtual machine through Elice's own `eci` command, so an account needs no machine made in the portal beforehand.

`eci` is the standalone binary Elice publishes at github.com/elice-dev/eci-cli for macOS arm64, Linux x86_64 and Windows x86_64. letify runs it as a separate process and never bundles or mirrors it. `eci` is found by the lookup [Installing external tools](#confirmed-tool-install) describes. When it is found nowhere, `letify login elice` asks `eci, Elice's command line, is not installed. letify can download eci <version> from Elice's GitHub release into ~/.letify/tools; it is Elice's software, not part of letify. Install it now? [y/N]: `. `y` or `yes` installs it as [Installing external tools](#confirmed-tool-install) describes and the login continues. Any other answer, and a login with `--no-input`, stops the login with the install command and `Install it with: letify setup eci`, and writes nothing. An Elice session start never asks and never installs; it raises `ProviderUnavailable` with the same text. `eci` is never installed without that answer or `letify setup eci`, because its release carries no license. When `eci_binary` names a program that is not on `PATH`, the error carries the install command for this system:

- macOS and Linux: `curl -fsSL https://raw.githubusercontent.com/elice-dev/eci-cli/main/scripts/install.sh | sh`
- Windows: `powershell -c "irm https://eci.sh/install.ps1 | iex"`

Every `eci` command runs with four environment variables and no `eci` configuration of the user's own:

| Variable | Value |
|---|---|
| `ECI_API_ENDPOINT` | the account's `endpoint`, default `https://portal.elice.cloud/api`. The public sector portal is `https://portal.gov.elice.cloud/api` |
| `ECI_API_TOKEN` | the account's access token |
| `ECI_ZONE_ID` | the account's `zone_id`, once one is chosen |
| `ECI_CONFIG` | `~/.letify/accounts/<alias>/eci.yaml` |

The token is never an argument and never printed. Reads pass `--format json`. A command that exits non zero raises `RuntimeFailure` naming the command, with any password replaced by `***`, and its standard error. When that standard error contains `401`, `403`, `unauthorized` or `permission`, the message starts with `Elice refused the access token or it lacks permission` and says a token is issued in the portal under User management, User access token.

**Which machine.** `machine_id` names an existing machine by name or UUID. Without it the machine is named `letify-<alias>` for an ondemand machine and `letify-<alias>-spot` for a spot one, with the alias lowercased and `_` replaced by `-`. A machine is found with `eci compute vm list --format json`, taking the row whose `name` or `id` equals it exactly. The name is how a later start finds the same machine, so nothing is written back to a configuration file.

**Start.** Starting a session runs these steps in order:

1. Find the machine.
2. A declared `machine_id` that is not listed raises `ProviderUnavailable` naming it.
3. A missing letify machine is launched. The instance type is the account's `instance_type` when set. Otherwise it comes from `eci instance-type list --format json`, keeping the rows whose `activated` is not `false`, because `eci` has no option to filter them: a GPU instance takes a row whose `devices` normalize to the instance's accelerator and number exactly the instance's device count, and `CPU` takes the row with no devices and the fewest `cpu_vcore`. No match raises `ProviderUnavailable` listing the names that were offered. The price type, price line and quota check follow Price type below. The password is generated: 20 characters with an upper case letter, a lower case letter, a digit and a symbol, and no three characters that run consecutively up or down such as `123` or `cba`. It is written to `~/.letify/accounts/<alias>/machine_password` with mode 0600 before the launch runs, so a launch that succeeds after letify is interrupted still has its password. The command is `eci compute vm launch --name <name> --instance-type <type> --password <password> --wait --no-spec`, where `--no-spec` keeps a launch spec the user saved as `default` from changing the machine letify asked for, with `--price-type spot` for a spot machine and `--image <image>` and `--size-gib <disk_gib>` only when the account sets `image` and `disk_gib`. Without them `eci` chooses Ubuntu 24.04 AI/GPU with 50 GiB for an accelerator type and Ubuntu 24.04 Standard with 20 GiB for a CPU type.
4. A machine with status `started` is used as it is. A machine with status `idle` is started with `eci compute vm start <name>`. Any other status is a transition, and `eci compute vm get <name> --format json` is read every 10 seconds until it is `idle`, for up to 300 seconds, before the start. After a start the status is read every 10 seconds until it is `started`, for up to 600 seconds. Either limit raises `RuntimeFailure` naming the last status, except when that status is `queued`: Elice has not placed the machine on a host, which is a capacity answer like a refused spot launch, so it raises `ProviderUnavailable` naming the machine and its instance type, and the machine is ended as A start that fails describes.
5. The address is the machine's first public IP in `eci compute vm get <name> --format json`: a string under a key containing `public_ip`, or the `ip` of the first entry of a list under such a key. No public IP raises `ProviderUnavailable` saying the machine has none. A machine reports `started` before its SSH server accepts connections, so after a launch or a start letify prints `letify: <name>: waiting for SSH on <address>` and tries a TCP connection to the address on the account's SSH port every 5 seconds, for up to 300 seconds, before any SSH step. A machine that was already `started` is not waited for. The limit raises `RuntimeFailure` saying SSH on the address did not answer.
6. Right after a launch, the host key recorded under `letify-<alias>` in `~/.letify/accounts/<alias>/known_hosts` is removed, because a new machine has a new host key even when Elice gives it the same public IP as a machine deleted earlier. A machine that was only started keeps its recorded key, so a changed key on it still fails the connection. Then letify's key is installed. The key is `key`, default `~/.ssh/id_letify`, generated as at login when missing. Its public half is appended to `~/.ssh/authorized_keys` of `user`, default `ubuntu`, the login user `eci` gives a launched machine, over one SSH connection that reads the password through `SSH_ASKPASS` from the password file. The password is therefore never an argument of letify's own SSH command. A machine letify did not launch must already accept the account's key.

The runtime's `external_id` is the machine name, and the session runs over forward SSH to the address.

**Stop.** An Elice machine letify launched is deleted at the end of the session unless the account is persistent. Ending a session acts once no other runtime of this provider is on the machine, and follows the account's `persistent` setting, default `false` for Elice. On a persistent account letify runs `eci compute vm stop <name>`: an idle machine bills no compute, while its disk and public IP keep billing, and the next session starts the same machine with its disk. On an account that is not persistent a machine letify launched is deleted with `eci compute vm delete <name> --cascade -y`, which removes its disk, network interface and public IP, so nothing keeps billing, and the next session launches a new machine. A machine the account names with `machine_id` is never deleted; it is stopped. A stop or delete that fails prints `letify: could not stop <name>: <reason>. Run 'eci compute vm stop <name>'` or `letify: could not delete <name>: <reason>. Run 'eci compute vm delete <name> --cascade -y'` and does not raise, because the session is already ending. `letify logout` deletes nothing on Elice.

**A start that fails.** When a session start raises after letify launched or started a machine for it and before the session runs, and no other runtime of this provider is on that machine, letify ends the machine as Stop describes, deleting it on an account that is not persistent and stopping it otherwise, and then raises the original error. So a failed start leaves nothing billing compute, and on a non-persistent account nothing billing at all. A launch Elice refused created no machine, so a start that fails there ends nothing and prints nothing about deleting one.

#### Price type <!-- id: elice-price-type -->

> An Elice machine runs ondemand or spot, chosen on the account and overridable on one instance.

`price_type = "ondemand"` or `"spot"` on the account, default `ondemand`. Any other value raises `ConfigError`. Elice's reserved pricing is not offered. `instance.priced("spot")` and `instance.priced("ondemand")` return a copy with that price type, the way `n * instance` returns a copy with `n` devices, and any other argument raises `ValueError`. The price type is part of the pool key. A spot machine may be stopped or deleted by Elice at any time.

A spot instance on a provider that has no spot pricing, which is every provider except `elice`, raises `UnsupportedMode` when its session starts. On Elice, spot on a CPU instance type raises `UnsupportedMode` before anything is created, because Elice offers spot for accelerator types only. A declared `machine_id` keeps the pricing it was created with, so a requested price type that differs from the machine's `pricing_type` raises `ConfigError` naming both.

Before a launch, letify reads `eci pricing list --resource-kind vm_allocation --format json` and prints `letify: <name>: <type> <price type> at <price> KRW/hour` from the row whose `name` is the instance type and whose `pricing_type` is the price type, or `letify: <name>: no <price type> price listed for <type>` when there is no such row.

An ondemand launch checks quota first, and a spot launch does not, because spot does not count against Elice's compute quota. letify reads `eci org info --format json`. A value of 0 for the instance type's id or name under `resource_quota.compute.instance_types`, or a `resource_quota.compute.devices` of 0 for an accelerator type, raises `ProviderUnavailable` saying the ondemand quota for that type is 0 and that the portal takes a quota request or `price_type = "spot"` avoids the quota. A quota that cannot be read prints `letify: <name>: the ondemand quota could not be read, launching anyway` and does not refuse.

A launch Elice refuses because the zone has no spot capacity raises `ProviderUnavailable` naming the instance type, rather than `RuntimeFailure`. Nothing was created, so there is no session to discard and retrying the call on a fresh runtime would ask the same zone for the same capacity again. letify recognises the refusal by `no spot capacity` in the command's standard error. The message says that Elice has no spot capacity for that type right now, and that a later retry or `price_type = "ondemand"` gets a machine. Every other launch failure stays a `RuntimeFailure`.

`Launcher.status()` reports `price_type` on each runtime, `ondemand` or `spot` on Elice and `None` elsewhere, and `letify status` prints it. An Elice `Usage` record carries the account's `price_type`, which `letify usage` prints and `--json` includes.

#### Spot preemption <!-- id: elice-spot-preemption -->

> A spot machine that Elice stopped or deleted is an infrastructure failure, raised as `SpotPreempted` and retried under the ordinary retry rule.

When a call on a runtime fails with `RuntimeFailure` or `ProtocolError`, the call path asks the provider to diagnose it before retrying. On Elice, for a spot runtime, the provider reads `eci compute vm get <name> --format json`. A machine that is gone, or whose status is not `started` while letify did not stop it, turns the failure into `SpotPreempted`, a `RuntimeLost`, carrying `machine`, `state` (the last status, or `deleted`) and `at` in Unix seconds. A read that itself fails leaves the original failure standing.

A preemption prints `letify: <name> was preempted by Elice (state <state>)`. When the machine still exists it also prints `letify: <name> keeps its disk and public IP, which keep billing. 'eci compute vm delete <name> --cascade' removes them`. letify removes nothing.

Recovery follows [Failure and retry](#failure-and-retry). The call already running fails, the runtime is discarded, and the call is retried up to `retries` times; when no retry is left, `SpotPreempted` itself is raised. A retry starts a machine again by the start steps above, so an idle machine is started and a deleted one is launched. There is no fall back to local execution. `spot_fallback = "none"` or `"ondemand"` on the account, default `none`, decides the price type of that retry. With `none` the retry uses spot again and prints `letify: <name> preempted, retrying on spot`. With `ondemand`, every later start of that instance in this process uses the ondemand machine and prints `letify: <name> preempted, retrying on ondemand machine <ondemand name>`.

A preemption loses the worker's memory and every session cache handle. Files survive only on the machine's disk, which includes the workspace root, when Elice stopped the machine rather than deleted it, and in volumes, which live in the store.

### Inventory

> A provider entry declares which accelerators the account can get and how many of each. That inventory is the only thing that bounds how much runs at once.

Three facts force this, and no launcher-level number can express any of them.

A Colab account's available accelerators depend on its state: the tier, and whether the compute unit balance is positive. So the kinds are per account, and they change without letify being told.

A shared department machine holds several cards in one box, and which indices are free moves with whoever else is logged in. So an entry names the indices it may use, `indices = "0-3"`, and at the moment a session starts letify takes only those registered indices that are actually free on the machine. A card another person is already computing on is skipped, not fought over.

A run can take more than one card. `device=lab.A100 * 2` asks for two, and on a four card machine that is two concurrent sessions rather than four. A number bounding how many sessions may exist cannot say that, which is the plain reason such a number is not in the declaration.

| Field | Means | For |
|---|---|---|
| `count` | How many of this accelerator the account can hold at once | A provider that assigns the device itself, such as Colab or Modal |
| `indices` | Which device indices on the machine letify may use, as `"0-3"` or `[0, 1, 6]` | A machine letify shares with other people, where it sets the visible devices itself |

An entry with `indices` has a count: the number of indices. An entry with neither is one of that accelerator.

For a `shell` or `tunnel` account, `letify login` writes this table from what the machine reports, as described under Logging in. An entry with no table is still usable: its accelerators are discovered on first access, as described under Instances.

Which registered indices are free is read with `nvidia-smi` at reservation time, not cached, because the answer changes while a run is queued. A card is taken as busy when another user is computing on it: a compute process on the card counts when it is not a worker of this client and is not owned by the login user. The login user is the operating system user letify runs as on that machine, the account's SSH user for `shell`, `tunnel` and `elice` and the current user for `Local`. A card running only the login user's own processes stays free for letify, and letify leaves those processes alone. When the login user is `root`, every compute process owned by `root` that is not a worker of this client counts as busy, because many people run as `root` on a shared machine and ownership proves nothing there. A process whose owner cannot be read, because its id is not visible in the namespace the query runs in, counts as busy, because ownership cannot be proven. Nothing else on the machine is inspected, and letify never kills anything.

The reading is taken on the machine that owns the cards. `Local` runs the queries itself. A `shell`, `tunnel` or `elice` account runs them over the account's link, two SSH commands per reservation: `nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits` maps each uuid to its index, and one `sh -c` script lists the compute processes with `nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits`, reads the owner of each listed process id with `stat -c %U /proc/<pid>`, and prints the login user with `id -un`. The owners are read in the same command as the listing, so a process id cannot be reused between the two.

A compute process is excluded when it is a worker of a session this client process started on that provider. A runtime records its worker's process id from the worker's `stat` reply when its persistent channel starts, and gives it up at shutdown. The worker keeps that id when it moves to the project interpreter, because the move is an `execv`. A process started by any other client process, letify or not, counts as busy.

A remote query that cannot run, because SSH failed, `nvidia-smi` exited non zero, `stat` is missing or the login user could not be read, raises `RuntimeFailure` naming the busy check. Treating the cards as free would put a run on a card someone else is computing on. When no registered index is free, the `InsufficientDevices` message names each busy index with the user names that own its processes, `unknown` for a process whose owner could not be read. Command lines are never read or shown.

A reserved session sets `CUDA_VISIBLE_DEVICES` to its reserved physical indices and `CUDA_DEVICE_ORDER=PCI_BUS_ID` in its worker before any user code runs, and keeps both when the worker moves to the project interpreter. The training code sees its cards as 0 upward in `nvidia-smi` order and needs to know nothing about which physical indices it was given. A provider that assigns the device itself sets neither.

### Instances

> An `Instance` is one accelerator shape on one provider account.

`colab.G4` is an `Instance`. It holds the provider, the accelerator name, the host placement, how many devices one session takes, and the core count, memory and VRAM the provider reported. `n * instance` returns a copy taking `n` devices, and `instance.priced("spot")` a copy with that price type, as [Price type](#elice-price-type) describes. An instance has no method that changes where the host code runs, because that is the declaration's `host`.

The device count is part of the pool key, because a session holding two cards is not interchangeable with one holding one.

Because an instance carries its provider, `device=colab.G4` fixes provider, account and accelerator in one argument. `let.providers.any.G4` defers the provider choice to the first declared provider that registers a matching accelerator, in configuration order.

Instance discovery is lazy and cached. A provider that must connect to enumerate its accelerators does so on first access, never at import time, and a configuration entry may list `gpus` or a `devices` table to skip the connection. `refresh()` asks again. A `shell` or `tunnel` account gets its `devices` table at login, so the connection on first access is the fallback for an entry written without one: a login where `nvidia-smi` did not answer, a password account, or an entry written by hand.

`Local` reads its accelerator names once per process, because asking `nvidia-smi` takes seconds on a laptop whose discrete GPU is asleep and the answer does not change while the process runs.

Accelerator names are normalized so they can be attributes. `NVIDIA RTX PRO 6000 Blackwell` becomes `RTX_PRO_6000`. Colab calls the same card `G4`, which is what its CLI accepts, and accepts `RTX_PRO_6000` as an alias for it.

Every provider that can start a session without an accelerator registers it as `CPU`, as `Local`, `Colab` and `Modal` do, and `cpu` finds it too. `Colab` creates such a session with `colab new` and no `--gpu` or `--tpu`. `Modal` creates such a sandbox with `gpu` null.

### GPU utilization

> How hard each declared instance's accelerator is working right now, read from the machine that owns it.

`letify utilization` reports, for each physical device, its utilization percentage, memory used against memory total, temperature and power draw. `nvidia-smi --query-gpu` is the single source for those readings, because it is the only reading present on every machine letify reaches and it needs no framework loaded.

Where the reading comes from depends on whether the machine outlives a session.

| Provider | Scope | Read from |
|---|---|---|
| `Local`, `Shell`, `Tunnel` | `machine` | The machine itself, with no session: `nvidia-smi` here for `Local`, and over the provider's link for `Shell` and `Tunnel`. One row per provider |
| `Colab`, `Elice`, `Modal`, `Kaggle` | `session` | Inside the instance's live session, by shipping the same reader function through the ordinary call protocol. A session owned by another process on this machine is read through its running call's control socket instead, as below. A session with no running call anywhere is not measured. One row per instance |

A `session` instance is looked up in this process's pool first. When the pool holds no session for the alias and accelerator, the run registry of [Controlling a running call](#run-control) is searched for a live run whose `provider` and `accelerator` match, and the first one is read. The read is the `exec` command of that section with a source that runs the same `nvidia-smi` query and prints its output, sent to the run's control socket with a 10 s limit. It opens no channel and starts no session, and the source runs on a thread of its own in the worker, so the body keeps running. When the run does not answer in time, the row's `reason` is the error text. When neither the pool nor the registry has a match, `reason` is `no live session, so nothing to measure`.

A `machine` reading is read-only. It runs the three `nvidia-smi` queries the busy check runs, starts no process on a card and reserves nothing. Each device in it also carries who holds the card:

| `holder` | Means |
|---|---|
| `letify` | This process has reserved the index |
| `others` | Another user is computing on it, by the busy check rule under Inventory. `users` names them |
| `mine` | Only the login user's own processes, or this client's workers, are computing on it |
| `free` | No compute process is on it |
| `unknown` | The utilization was read but the owner query failed |

The first row of that table that applies wins. A `session` device has `holder` set to `None`.

A `session` instance with no live session reports no devices and says why, because starting a session to measure its load would cost money and change the answer. A machine without `nvidia-smi`, or one the link cannot reach, reports no devices with that as the reason. Neither is an error: every declared provider is listed either way. `--json` prints the rows with `alias`, `accelerator` (`None` for a `machine` row), `scope`, `devices` and `reason`.

The command prints one block per provider, with the same header, indent, gauge characters, colour and width rules as `letify usage`:

```
dept_gpu  shell
  gpu0  Tesla P100-PCIE-16GB  free
    load   [████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]  20%
    memory [████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]  10%  1.6/16.0 GiB
    41C  38W

colab_pro_plus  colab
  no live session, so nothing to measure
```

A card's header line is `gpu<index>  <name>  <holder text>`, where the holder text is `reserved by letify`, `busy: <users>`, `in use by your processes`, `free` or `holder unknown`, coloured cyan, red, yellow, green and not at all. The load line is left out when the card reports no utilization, the memory line when it reports no total, and the last line holds whichever of temperature and power the card reported. Each gauge is 16 to 40 cells: the terminal width minus 4 columns of indent, 7 of label, 2 brackets, 5 of percentage and 16 of memory text. Both gauges are coloured by the unused share with the thresholds `letify usage` uses. A `session` row's reason is printed as `<accelerator>: <reason>`, or once without the accelerator when every instance of the provider gives the same reason.

The reading is taken at the moment it is asked for and carries no history. A load that has to be watched over time belongs in the caller's own loop, not in a CLI that shells out to `nvidia-smi` per poll.

## Execution modes

> Two modes exist. `host` picks between them and nothing derives it.

**Function shipping** (`host="remote"`) serializes the declared function with cloudpickle and runs it inside the runtime. The whole loop executes there, so its host synchronizations never cross the network.

**PyTorch forwarding** (`host="local"`) keeps Python, the data and the libraries in the local process and forwards PyTorch operators to a worker that holds the GPU. It supports PyTorch only. The local process needs any PyTorch build, a CPU build included, and the operators run on real CUDA tensors on the runtime. Local data and the local environment stay in place, at the cost of one network round trip at every point where the host reads a value back from the device. [PyTorch forwarding](#pytorch-forwarding) describes the mechanism.

The declared function runs in the calling process, inside a session whose device worker is started on first use. It is not retried: a failure part way through has already run the function's side effects here once.

### Placements a provider cannot serve <!-- id: remote-only-providers -->

> A provider whose class sets `serves_host_local = False` cannot be declared with `host="local"`, and both the type checker and the decorator say so before anything runs.

`Kaggle` sets it, because the kernel channel is the only link letify opens to a session: Kaggle offers no inbound port and letify dials no link out of the session (see Kaggle). That channel carries base64 lines through a proxy at about 9 MiB/s up and 1.5 MiB/s down, measured from Seoul, which cannot carry a device stream. It is a throughput limit of the link letify has, not a rule of Kaggle's. The refusal happens in two places:

1. **The type checker.** The generated provider types annotate each accelerator of such an account as `RemoteOnlyInstance`, and `Launcher.function` has two overloads: one takes `RemoteOnlyInstance` with `host` typed `Literal[letify.remote, "remote"]` and no default, the other takes `Instance` or `AnyInstance`. `RemoteOnlyInstance` is not a subtype of `Instance` to a type checker, so `host=letify.local`, `host="local"` or no `host` at all matches neither overload and pyright and mypy report an error. At run time `RemoteOnlyInstance` is `Instance`. `letify.local` and `letify.remote` are `Final`, so a type checker sees their literal values.
2. **The decorator.** `@let.function` raises `UnsupportedMode` naming the account and `host='remote'` when the resolved placement is local and the instance's provider does not serve it, at decoration, before any call. `let.providers.any` requests are checked when they resolve, in `check_mode`.

The same mechanism fits a limit that makes a declaration impossible, such as `Modal`'s. It is not used for `has_fast_path`, because a slow path is a warning and the declaration still runs.

A provider refuses a mode only when it cannot serve it. `Modal` refuses `host="local"` because it exposes function calls into a container and there is no device to forward at. `host="local"` is refused with `UnsupportedMode` when PyTorch does not import in this process or is older than 2.1. A provider without a fast path warns with its expected round trip and then runs, because the choice belongs to whoever wrote the declaration.

### Efficiency model

> Time per step under forwarding is `T + n * d + k * RTT`, where `T` is GPU time per step, `n` is operators per step, `d` is the local dispatch cost per operator and `k` is host synchronizations per step. Efficiency against a direct run is `T / (T + n * d + k * RTT)`.

`n * d` is paid in the local process whether or not the link is fast. `k * RTT` is paid only at a synchronization, because every other operator is queued and sent without waiting. Batching makes the round trip count equal `k`, independent of `n`.

The targets, for the benchmark model in [NETWORK.md](NETWORK.md#pytorch-forwarding-on-dept_gpu):

| Quantity | Target |
|---|---|
| `d`, local dispatch per operator | at most 100 us |
| Round trips per step with no host read | 0 |
| Round trips per `loss.item()` | 1 |
| Operators per round trip, reading once per 50 steps | at least 1000 |
| Copies of 256 MiB each way | limited by the link, not by letify |

`letify.remoting.efficiency(step_seconds, syncs, round_trip_ms)` computes the `k * RTT` part.

The table below holds for workloads whose GPU step is long, where `n * d` is negligible against `T`. Numbers for an RTX PRO 6000 with NVFP4, a 0.5 s micro step, at a 150 ms round trip:

| Workload | Function shipping | Forwarding, default settings | Forwarding, tuned |
|---|---|---|---|
| LoRA fine-tuning | about 99 percent | 53 percent | about 96 percent |
| Decode, batch 1 | hundreds of tokens per second | 2 to 7 tokens per second | unchanged |
| Evaluation, teacher forcing | about 99 percent | about 99 percent | about 99 percent |

`k` is about three for a default Hugging Face training step: the trainer's NaN filter every step, the SDPA attention mask check every forward, and logging or the gradient scaler. Tuning means turning the NaN filter off, removing the mask check with fixed length packing, and moving logging to the gradient accumulation boundary, which leaves about one synchronization per optimizer step.

A faster GPU makes forwarding worse, because `T` shrinks while `RTT` does not. The same step on an L4 in bf16 takes 1.8 s and reaches about 80 percent where the RTX PRO 6000 reaches 53 percent.

Decoding fails at any useful latency. A decode step for 4-bit weights on an RTX PRO 6000 is 2 ms to 3 ms and synchronizes once or twice per token, so throughput is bounded near `1000 / (k * RTT)` tokens per second regardless of the card.

`letify efficiency` exposes the formula on the command line.

## Channels

> A channel is how letify talks to a runtime, and which kind a provider offers decides what letify can do there.

A **persistent channel** keeps one worker process alive behind a pipe pair. Messages are binary frames, so the worker process with its session cache, the blob table and anything written to disk all survive between calls.

A **one-shot channel** can only run a command and collect its output. Every call starts a fresh process, so nothing persists. It exists because some transports offer nothing more, and it refuses the operations that need persistence rather than pretending.

The worker source cannot be sent on standard input as a script, because `python -` reads to end of file before compiling anything and the pipe has to stay open for requests. A small bootstrap stub passed with `-c` reads one line holding a decimal byte count from `sys.stdin.buffer`, reads that many bytes of UTF-8 worker source, executes them, and leaves standard input where it was. From then on both pipes carry frames only. The count line is `<byte count> <digest>`, where the digest is the first 16 bytes of the source's
blake2b in hexadecimal, from `hashlib` so the stub needs nothing installed. The stub exits rather
than compiling when either disagrees: `the letify worker source arrived short: <read> of <expected>
bytes`, or `the letify worker source arrived corrupted: <read> bytes, digest <found>, expected
<wanted>`. A program cut or shifted anywhere fails as a `SyntaxError` at whatever construct the
damage landed inside, which names the symptom and hides the cause. The count alone is not enough,
because a transport that loses one run of bytes and gains another of the same length keeps the count
intact: a Kaggle session reported an unterminated triple-quoted string at a line that holds no quote
in the source, which is what a shifted source looks like and what a digest catches.

### Frames <!-- id: frames -->

> Every message on a persistent channel is a sequence of binary frames with a 16 byte header. Nothing is base64 encoded and no pipe is opened in text mode.

A frame is a header followed by `length` payload bytes. The header is `struct.Struct("<2sBBIQ")`:

| Field | Size | Value |
|---|---|---|
| magic | 2 bytes | `b"LF"`. Any other value is a `ProtocolError` |
| type | 1 byte | the frame type below |
| flags | 1 byte | 0, reserved |
| stream | 4 bytes | the stream id, unsigned, little endian |
| length | 8 bytes | payload bytes that follow, unsigned, little endian |

| Type | Name | Direction | Payload |
|---|---|---|---|
| 1 | `HELLO` | worker to client | the interpreter's `<major>.<minor>` in ASCII |
| 2 | `REQUEST` | client to worker | a message head |
| 3 | `REPLY` | worker to client | a message head |
| 4 | `DATA` | both | the next bytes of the out-of-band buffers of the message open on `stream` |
| 5 | `STDOUT` | worker to client | raw bytes the worker wrote to file descriptor 1 |
| 6 | `STDERR` | worker to client | raw bytes the worker wrote to file descriptor 2 |
| 7 | `SHUTDOWN` | client to worker | empty. The worker exits |

Streams multiplex the one pipe pair. Stream 0 carries `HELLO`, `STDOUT`, `STDERR` and `SHUTDOWN`. Each request takes the next odd stream id from 1 upward, and its `REQUEST`, its `REPLY` and the `DATA` frames of both use that id. Stream 2 carries the PyTorch device executor's messages, as [Transport](#forwarding-transport) describes.

A message is one Python object. It is pickled with protocol 5 and a `buffer_callback`, so every `PickleBuffer` inside it, such as a `bytearray`, a `bytes` value of 1 MiB or more at the top level or inside a list, tuple or dict, or a NumPy array, becomes an out-of-band buffer instead of being copied into the pickle. The head frame's payload is `<I>` buffer count, `<Q>` length of each buffer, then the pickle. The buffers follow in order as `DATA` frames of at most 8 MiB each. The sender writes each frame with `os.write` on a `memoryview` of the buffer, so no joined copy is made. The receiver preallocates one buffer per out-of-band buffer and fills it with `readinto`, then unpickles with `buffers=`. The high bit of a buffer's 8 byte length marks a buffer that unpickles as a `bytes` value. For such a buffer the receiver allocates an uninitialized `bytes` object of that length with `PyBytes_FromStringAndSize(NULL, n)` through `ctypes` and reads into it, so the unpickled value is that object and no copy is made. Where `ctypes` is unavailable it reads into a `bytearray` and `bytes()` copies it once. Any other buffer is read into a `bytearray`. Peak memory for a `bytes` value is therefore one copy on each side.

A PyTorch tensor is pickled by letify's own reducer rather than by `Tensor.__reduce_ex__`, which copies the whole storage into the pickle. The reducer applies to an object of exact type `torch.Tensor` or `torch.nn.Parameter` on the CPU, with a strided layout, no autograd history of its own (a leaf) and at least one element. Such a tensor, made contiguous first when it is not, pickles as `torch.frombuffer` over its bytes, then `reshape` to its shape, then `requires_grad_` when it requires grad, and `Parameter` wraps it when it was one. Its bytes are a `PickleBuffer` when they are 64 KiB or more, so they travel as an out-of-band buffer written from the tensor's own memory, and a `bytearray` copied into the pickle otherwise. Every other tensor keeps PyTorch's own pickling. The reducer references PyTorch functions only, so a worker without letify unpickles it, and a message without tensors pays nothing for it. The same reducer is used by `wire.dumps`, by `codec.dumps_call_parts` on top of cloudpickle, and by `codec.pickle_value_parts` on top of cloudpickle for the `put_blob` pickle of [argument addressing](#argument-addressing). A view is sent as the bytes it covers, not the whole storage it views, and two tensors that share one storage arrive as two separate tensors.

On Linux both ends set every pipe they frame over to 1 MiB with `fcntl(F_SETPIPE_SZ)`, capped at `/proc/sys/fs/pipe-max-size`, so an 8 MiB chunk crosses in 8 writes instead of 128. A descriptor that is not a pipe, or a system that refuses, keeps its size.

Frames of different streams interleave. A writer holds the write lock for one frame at a time, so a `stat` or `lease` request is sent between two 8 MiB chunks of a large upload, and a reply is not delayed behind another stream's data.

A 64 MiB value moves at least 300 MiB/s in each direction through a local worker. The test `a_64_mib_value_moves_at_least_300_mib_per_second_each_way_on_this_machine` checks that floor as it stands, except when the `CI` environment variable is set: a shared runner moves bytes at a rate that varies several times between runs, so there the floor is 5% of the rate of a plain socketpair copy of 64 MiB measured in the same process. The measurements behind the 5% are in the pull request of the commit that introduced it.

The worker announces itself with a `HELLO` frame naming the version of the interpreter it runs on. A worker asked to move to another interpreter replies, then replaces its process with `os.execv(<interpreter>, [<interpreter>, "-u", "-c", <bootstrap stub>])` on the same pipes, and the channel sends the worker source again and waits for the new `HELLO`. No other request is sent between the `reexec` request and that `HELLO`.

### Worker output <!-- id: worker-output -->

> The worker's standard output and standard error are streamed to the client as they are written, and written live to the client's own standard output and standard error.

Before it sends `HELLO`, the worker duplicates the pipe it was started on to a private descriptor for frames, and points file descriptors 1 and 2 at two new pipes with `os.dup2`. One thread per pipe reads up to 64 KiB at a time and sends each read as a `STDOUT` or `STDERR` frame. So `print`, `sys.stderr`, `logging`, warnings, tracebacks and output from C extensions all arrive the same way, and a `\r` progress bar arrives as the bytes it wrote.

The client writes each `STDOUT` payload to its own `sys.stdout` and each `STDERR` payload to its own `sys.stderr` as it arrives, while the call is still running. A call's reply is held until everything the body wrote is framed, so the output of a call is already on the caller's own standard output when the call returns and a `print` the caller makes next comes after it. The worker reaches that by writing a token to each captured descriptor after flushing it and waiting for the thread that reads that descriptor to reach the token: the pipe is read in order, so every byte written before the token has been framed by then, and the token itself is never forwarded. Waiting on the reading thread's own state instead would not be enough, because it has read bytes it has not yet framed. The wait gives up after 2 seconds and replies anyway, since output is not worth losing a result over. Every op that runs a program waits, which is `call` and `exec`; a `stat` or a lease renewal does not, because they write nothing and are on the hot path. `Launcher(stream_logs=False)` turns that off. The client keeps at most the last 64 KiB of output per request, which is what `Channel.request` returns as its logs and what a `ProtocolError` quotes when the worker dies. No output is held until a call returns.

The client reads the process's own standard error, where SSH and the bootstrap stub report failures, on a thread that keeps the last 64 KiB. No pipe is left unread, so no amount of output can block the worker.

Nothing in this path runs per training step. A `print` inside a loop costs one pipe write in the worker, and the loop does not wait for the client.

### Waiting for a reply <!-- id: waiting-for-a-reply -->

> Requests on one persistent channel may overlap. There is no lock across a whole call.

Any number of threads may send requests on one channel. Whichever waiting thread holds the read lock reads the next frame and hands it to the request it belongs to, so a `stat` or a lease renewal sent while a call runs gets its reply while the call is still running. On the worker, `stat` and `lease` are answered by the thread that reads frames. Every other request is queued and run in order on the worker's main thread, so user code runs on the main thread.

A request may be answered by more than one reply. Each reply of such a request carries whether it is the last, and the local process reads them in order on that request's stream until the last one arrives, which is when the stream id is released. The worker sends them from the thread that runs the request and never waits for the local process between two of them. `data_stream`, which [Writing back](#project-data-write-back) describes, is the only request answered this way.

A stream may also carry more than one request. The local process sends them in order on one stream without waiting for a reply between two of them, and the worker answers each with one reply, in order, on that stream. The local process keeps at most 8 of them unanswered, so the worker holds at most that many it has not yet served, and it reads the replies whenever it has to wait for room and once more before it releases the stream id. A failed reply ends the sequence and raises. `data_put`, which [Where the bytes come from](#project-data-transfer) describes, is the only request sent this way.

A request that passes its timeout kills the worker process, which ends every read, and raises `RuntimeFailure`.

A body may fork, as `multiprocessing` and a `DataLoader` with `num_workers > 0` do. The thread that reads frames may hold the lock of `sys.stdin` at the fork, so every process forked from the worker replaces `sys.stdin` with `/dev/null` before anything else runs in it, and a child that closes `sys.stdin`, as `multiprocessing` does, never waits for that lock. On Linux each process forked from the worker asks for `SIGKILL` when the worker's main thread exits (`prctl(PR_SET_PDEATHSIG)`), so a worker killed by a timeout or closed with its session takes its forked children with it. A worker that closes its pipe fails every open request with `ProtocolError` quoting the last output.

The worker never installs anything into the interpreter it starts on. Everything it runs before it moves to the project interpreter uses only the standard library: the ready line, workspace preparation, the environment build and the move itself. The worker imports cloudpickle only when it loads a call, so a system Python that lacks cloudpickle and refuses `pip install`, as an externally managed Python under PEP 668 does, still starts the worker. blake3 and letify are likewise imported only after the move, and blake3 falls back to blake2b where it is absent.

### Modal adapter <!-- id: modal-adapter -->

> The letify process never imports `modal`. A small adapter runs in its own uv environment and letify talks to it in JSON lines over its standard input and output.

The adapter is `letify/providers/modal_adapter.py`. It imports only the standard library and `modal`, so it runs by file path and needs none of letify's own dependencies. letify starts it with:

```
uv run --no-project --python 3.12 --with "modal>=1.0,<2" python -P <path to modal_adapter.py>
```

`-P` keeps the adapter's directory off `sys.path`, so `import modal` finds the Modal package and not `letify/providers/modal.py` beside it.

The Modal version range is pinned in `tools.MODAL`. The adapter runs with `MODAL_CONFIG_PATH` set to `~/.letify/accounts/<alias>/modal.toml`, and with any inherited `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` and `MODAL_PROFILE` removed. The profile Modal uses is the one the sign in activated in that file. So the account file alone decides which Modal account acts, and two accounts coexist on one machine.

The protocol is one JSON object per line. letify sends `{"id": <int>, "op": <name>, ...}` and waits for the line with the same `id`. The adapter answers `{"id": <int>, "ok": true, "value": <any>}`, or `{"id": <int>, "ok": false, "kind": <kind>, "error": <text>}`. `kind` is `unavailable` when `modal` cannot be imported, `not_found` when a volume path does not exist, and `failure` otherwise. Requests are answered one at a time, in order.

| Op | Fields | Value |
|---|---|---|
| `hello` | none | `{"modal": <installed Modal version>}` |
| `create` | `app`, `args`, `packages`, `gpu`, `timeout`, `idle_timeout`, `memory`, `volumes`, `ports` | `{"sandbox": <id>}`. Runs `app` as an ephemeral app on first use, builds `debian_slim` with `packages` installed, and starts `args` in a sandbox. Each port in `ports` is exposed with Modal `encrypted_ports` |
| `tunnel` | `sandbox`, `port` | `{"host": <text>, "port": <int>, "tls": <bool>}`. The address that reaches `port` inside the sandbox, from `Sandbox.tunnels()`. `tls` is true when the connection has to be made with TLS, which an encrypted port needs |
| `write` | `sandbox`, `data` | `null`. `data` is base64 of at most 1 MiB. Writes the decoded bytes to the sandbox's standard input and drains it. Modal refuses a write that would buffer more than 2 MiB, so the channel splits a larger frame into `write` requests of 1 MiB, in order |
| `read_until` | `sandbox`, `prefixes` | `{"lines": [...], "eof": <bool>}`. The sandbox's stdout lines up to and including the first that starts with one of `prefixes`, or every line left when the stream ends |
| `poll` | `sandbox` | the sandbox's exit code once it has ended, or `null` while it runs. Polls this adapter's own sandbox, or one found with `modal.Sandbox.from_id`. The provider sends it from a second adapter process and closes that process afterwards |
| `terminate` | `sandbox` | `null`. Also ends a sandbox this adapter did not create, found by id |
| `billing_summary` | none | `{"metered_cost": <text>, "billed_cost": <text>, "credits": <text>, "start": <Unix seconds>, "end": <Unix seconds>}` for the current month, from `modal.Workspace.billing.summary()`. Amounts are decimal text in USD. `credits` is the `Credits` adjustment, negative when credit was applied |
| `volume_put` | `volume`, `version`, `path`, `data` | `null`. `data` is base64 |
| `volume_get` | `volume`, `version`, `path` | base64 of the file |
| `volume_list` | `volume`, `version`, `path` | the paths under `path`, recursively |
| `volume_delete` | `volume`, `version`, `path` | `null`. Removes the file or directory at `path`. A missing path is not an error |

Every volume op creates the volume when it is missing, as version `version`.

The persistent channel to a sandbox starts on that sandbox's standard input and output, carried by `write` and `read_until`. The sandbox runs the bootstrap stub `python3 -u -c BOOTSTRAP`, and the worker source goes out first as the byte count line and source described above. Modal returns a sandbox's standard output as text, so the source the channel sends sets `_LETIFY_TEXT_FRAMES = True` after the frame code, and that worker writes each frame as lines of base64 of the frame's bytes, each line encoding at most 36 KiB, so no line is longer than 48 KiB. Modal delivers a stdout line longer than 64 KiB as several lines, which are not base64 on their own, and ends the stream on a line of 768 KiB. Each line decodes on its own, because 36 KiB is a multiple of 3 bytes. The channel reads those lines with `read_until` and `prefixes` `[""]`, one line per request, and joins the decoded bytes back into frames. Frames sent to the sandbox are raw bytes, base64 encoded only inside the `write` request. A `read_until` that ends at end of stream without a reply raises `ProtocolError`.

A missing uv raises `ProviderUnavailable` naming uv. A reply of kind `unavailable` raises `ProviderUnavailable` for `modal`. An adapter process that exits, or prints a line that is not the reply it was waiting for, raises `RuntimeFailure` carrying the adapter's standard error, because that is an infrastructure failure. A reply of kind `failure` raises `RuntimeFailure` with the adapter's message. One adapter process serves one provider or one backend and exits when its standard input closes.

#### Ending a sandbox while a request is blocked <!-- id: modal-abort -->

> A sandbox is terminated through a second adapter process, so a request blocked in the first adapter cannot keep the sandbox running.

A `read_until` blocks until the sandbox prints a line, and the adapter answers one request at a time. So while a call runs, the adapter that carries it cannot take a `terminate`.

- `Adapter` records the id of every sandbox `create` returned, until a `terminate` for it succeeds.
- A request interrupted after its line was written and before its reply was read, by `KeyboardInterrupt` or any other exception, leaves the adapter out of step. Every later request on that adapter raises `RuntimeFailure` without writing anything.
- `Modal.stop` and the `SHUTDOWN` frame written by `SandboxChannel.close` wait at most 5 s for the adapter's lock. Other requests wait as long as they need.
- `Adapter.abort()` starts a second adapter process for the same account, sends it `terminate` for every recorded sandbox, and closes it. It then kills the first adapter's process group with `SIGKILL`. The first adapter is started in its own session, so that group holds only the adapter and its children. An aborted adapter is closed, and the provider starts a new one for its next request.
- `Modal.stop` calls `abort()` when the adapter is out of step or its lock is still held after 5 s. The call timeout watchdog calls it through `SandboxChannel._kill`, so a call past its `timeout` ends its sandbox too.
- The adapter's `terminate` for an id it did not create finds the sandbox with `modal.Sandbox.from_id` and terminates it. A sandbox that is already gone is not an error.

Modal also bounds a sandbox that nothing terminates. `create` passes `idle_timeout`, the entry option `idle_timeout`, 600 s by default, after which Modal terminates a sandbox that is idle. That is the bound that stops an abandoned sandbox billing, because an abandoned one is idle by definition once its worker has no one to answer.

It passes `timeout`, the entry option `timeout`, as the sandbox's maximum lifetime, and the default is the longest Modal accepts, 86400 s, measured as accepted. It is not a shorter number letify picked, for the reason The declaration gives for `timeout` having no default: a deadline letify invented would end a two hour training run at whatever hour it guessed. The default was 3600 s, exactly one hour, and it ended two Modal sessions of a real training run at one hour each with nothing saying why, which is that sentence happening. An account that wants a hard cap sets `timeout` itself.

It passes `memory`, the entry option `memory_gib` converted to MiB, as the sandbox's memory request, and passes nothing when the account does not set it, so Modal's default applies. A training process whose RAM grows past what the sandbox gets is killed with SIGKILL, which the channel sees as a worker that stopped without replying; an account whose runs need more sets `memory_gib`, for example `memory_gib = 64`. A value that is not a positive number raises `ConfigError` naming `memory_gib`.

A sandbox that reaches that lifetime takes its worker with it, so the channel sees a worker that stopped without replying. Where the session's age is within a minute of the lifetime letify asked for, the failure says so instead of listing causes: `the Modal sandbox reached the <seconds> s lifetime letify asked for; raise timeout on the account to run longer`.

Otherwise a Modal worker that stopped without replying is followed by one `poll` of its sandbox from a second adapter process, waiting at most 30 s for the exit code, and the failure names what the poll found instead of listing causes: `the Modal sandbox exited with code <n>` for a sandbox that ended, with `, which is SIGKILL, most often the container running out of memory` added for 137, and `the Modal sandbox is still running, so the worker process died inside it` for one still running. A poll that fails or times out leaves the message as it was. The message is what tells an out-of-memory kill from a preemption, which a training run that died twice in one day could not.

A worker reached through a subprocess (`PersistentChannel`, for example `ssh` to a Colab or Kaggle machine) that exits before it says hello, or while a call is running, has its exit code named in the message text, so a user can tell a lost connection from a kill from a crash. A signal death is reported as the shell does, 128 plus the signal number. The message reads `the worker exited with code <n>` followed by a short meaning: `255` adds `: ssh could not reach or lost the machine`, `128+N` adds `: killed by signal N`, with `137` adding `, which is SIGKILL, most often out of memory`, and any other nonzero code adds nothing. A worker that never said hello reads `the worker exited before it was ready, with code <n>` followed by the same meaning. The last 2000 characters of the process's standard error follow under `--- last remote output ---`, and the startup failure also keeps the whole text as its `stderr` attribute. A channel whose provider can name a cause itself, such as Modal, keeps that cause. When the command's program is `ssh` or `ssh.exe`, `PersistentChannel` starts it as `ssh -E <file> ...`, with a fresh temporary file per channel placed right after the program. The ssh of a worker channel is never a client of a shared connection (see "SSH authentication"), so its own transport errors (`Connection to <host> closed by remote host.`, `Timeout, server not responding`, `Broken pipe`) reach its standard error and this file. A death message, both before hello and during a call, appends the last 2000 characters of the file under `--- ssh log ---` when it is not empty, after the standard error of the ssh client. Other commands are not changed. The file is deleted when the channel closes.

### Modal data channel <!-- id: modal-data-channel -->

> Once the worker has said hello over the sandbox's standard input and output, the channel moves its frames to a TCP connection through a Modal encrypted port. Standard input and output stay the control path and the fallback.

`Modal.open_channel` creates the sandbox with `ports` `[DATA_PORT]`, where `modal.DATA_PORT` is 8765. The provider option `data_channel = false` creates it with no port and keeps every frame on standard input and output.

After each `HELLO` that arrives over standard input and output, the first and the one after every `reexec`, the channel opens the data channel:

1. It makes a token of 32 random bytes with `secrets.token_hex(32)` and sends the request `{"op": "listen", "port": DATA_PORT, "token": <token>, "wait": 60}` over standard input and output.
2. The worker's frame reader answers that request itself, before reading another frame. It binds `0.0.0.0:<port>` with `SO_REUSEADDR`, sends the reply, and accepts connections until one authenticates, `wait` seconds pass, or a byte arrives on standard input.
3. The channel asks the adapter for `tunnel` on `DATA_PORT` and connects to that host and port with a 30 s timeout, wrapping the socket in TLS with the tunnel host as server name when `tls` is true. It sets `TCP_NODELAY` and writes the line `LETIFY-DATA <token>\n`.
4. The worker reads that line within 10 s and compares the token with `hmac.compare_digest`. A connection that sends anything else is closed and the worker accepts again. On a match it closes the listener, sends `HELLO` on the connection, sends every later frame there as binary frames under the old sender's lock so no frame is split, and its frame reader reads frames from the connection instead of standard input.
5. The channel waits for that `HELLO` and then carries every request over the connection.

TLS comes from the Modal tunnel. The channel's side of TLS is an `ssl.SSLObject` over two `ssl.MemoryBIO` buffers, not an `ssl.SSLSocket`, because the thread reading frames and a thread writing a request run at the same time and OpenSSL does not allow two threads inside one TLS object. One lock guards the TLS object and its buffers. A second lock orders the encrypted bytes on the socket. Socket reads and writes happen outside the first lock, so a write blocked on a full socket never stops the reading thread from decrypting. Each write encrypts at most 1 MiB. The token is what stops another client of the public tunnel address from speaking the protocol, and it travels only over the adapter's authenticated control path.

#### Parallel data streams <!-- id: modal-data-streams -->

> The data channel is `N` TCP connections through the same tunnel, called lanes, and a write of 1 MiB or more is split across all of them, because one TCP stream over a path with a round trip near 190 ms carries about 12 MiB/s.

`N` is the provider option `data_streams`, an integer from 1 to 16, 4 when it is not set. Any other value raises `ConfigError` naming the account. `data_streams = 1` is the single connection described above, with no segment framing.

With `N` above 1:

1. The `listen` request carries `"streams": N`. Lane 0 authenticates with the line `LETIFY-DATA <token>\n` and lane `i` from 1 to `N - 1` with `LETIFY-DATA <token> <i>\n`. The channel opens the `N` connections at the same time. The worker accepts until every lane from 0 to `N - 1` has authenticated once, and closes a connection with a wrong token, an index out of range or an index already taken. Only then does it close the listener and send `HELLO`.
2. The frames of both directions become one byte stream carried as segments. A segment is a frame header, `wire.HEADER`, with type 8 `SEGMENT`, flags 0, stream set to the lane index and length set to the segment's bytes, followed by the 8 byte little endian offset of its first byte in the byte stream, then the bytes. `SEGMENT` appears only on a lane, never inside the byte stream.
3. A write shorter than 1 MiB (`wire.STRIPE_MIN`) is one segment on lane 0, sent by the writing thread. A longer write is cut into `N` pieces of `ceil(length / N)` bytes, the last one shorter or absent, and piece `i` goes on lane `i`. Lane 0's piece is sent by the writing thread and every other piece by that lane's own sending thread, and the write returns once every piece is sent. One lock holds a write from its offset to its last piece, so offsets follow write order. The 8 MiB `DATA` chunks of [Frames](#frames) are writes, so a large buffer crosses all lanes chunk by chunk.
4. Each end has one reading thread per lane. It reads segments and hands them to one reassembly buffer keyed by offset, and the frame reader takes bytes from it in offset order only. A lane whose next segment does not start at the next undelivered offset waits before reading its bytes while the buffer holds more than 64 MiB (`wire.STRIPE_HOLD`), so memory held out of order stays bounded. A segment whose magic or type is wrong, or whose offset repeats bytes already received, ends the stream.
5. The byte stream ends for its reader once every lane has reached end of stream or failed, and the bytes received in order before that have been delivered. The channel handles that as a closed connection. One lane ending leaves the others running, because a worker that replies to `reexec` and then replaces its process closes all lanes at once, and the reply may still be arriving on another lane when the first end of stream does. A malformed segment ends the stream at once. Shutting the socket of every lane is how closing and a request timeout end a blocked read.

While the channel waits for `HELLO` each read waits at most 30 s, and a lane reading thread treats a socket timeout as no data yet. After `HELLO` reads wait without a limit.

Socket buffers are left to the kernel. `SO_SNDBUF` and `SO_RCVBUF` are never set, because setting them turns off the kernel's buffer tuning and the value is capped at `net.core.wmem_max`, 212 KiB by default.

The tunnel's host name is new when the sandbox is, so a resolver that is asked for it too early can
answer that it does not exist and keep that answer cached. Resolution is therefore retried for
`DATA_OPEN_WINDOW`, 30 s, every 3 s, before the channel gives up. Measured on a host where
`github.com` always resolved and a freshly created tunnel name did not, three sessions in a row fell
back, and 7.6 GB then went over standard input and output, where one piece held the control path long
enough for the lease renewal to miss its 60 s timeout and the worker pipe closed. Mornings on the
same host reached 45 to 90 MiB/s on the same path, so the fallback was the whole difference.

When the window ends without a connection, or a `tunnel` request fails, or no `HELLO` arrives within
30 s, the channel prints one line on stderr, `letify: <runtime>: the data channel did not open
(<reason>, host <name>); frames stay on standard input and output, which the control path shares, so
a large transfer there can starve the lease`, and keeps using standard input and output. The host name
is named so a reader can resolve it themselves. The channel tries again on the next call rather than
staying that way, because the name may simply have been too new. The worker returns to reading standard input when a byte arrives there or its `wait` ends without an authenticated connection, so a request the channel sends over standard input after a failure is answered without waiting for `wait`.

A `reexec` request goes over the data connection. The worker replies there and replaces its process, which closes the connection. The channel then sends the worker source over standard input, waits for `HELLO` there, and opens the data channel again.

Closing the channel sends `SHUTDOWN` over the connection that carries frames and closes the socket. A connection that ends while requests are open fails them with `ProtocolError`, as a closed pipe does. A request timeout closes the socket, which ends the blocked read.

The adapter never deploys an app. `create` starts `modal.App(app).run()` the first time it sees an app name and holds that context for the adapter's lifetime. When standard input closes, the adapter terminates its remaining sandboxes and then leaves every app context, which stops the ephemeral app. An adapter that dies stops sending Modal's client heartbeat, and Modal stops the ephemeral app for it. So no app named `app` stays on the account after letify stops.

## Call protocol

> A call is a serialized function plus arguments, and the outcome comes back on the same channel.

The local side pickles `(function, args, kwargs)` with cloudpickle, protocol 5 and a `buffer_callback`, and sends `{"op": "call", "payload": <pickle>, "buffers": [<out-of-band buffers>]}` as one message in [frames](#frames). The outcome comes back as the message `{"ok": True, "value": <value>}` or `{"ok": False, "error": <text>, "traceback": <text>}`, so a large returned value travels as out-of-band buffers too.

Base64 appears only where a transport carries text: the one-shot driver, the Colab contents API, and the JSON lines of the Modal adapter.

On a one-shot channel the call travels inside a driver script that prints its base64 encoded outcome between `__LETIFY_RESULT_BEGIN__` and `__LETIFY_RESULT_END__`, so it can be found in a stream that also carries the user's prints. Absence of the marker is not a protocol quirk: it means the remote process died, and letify reports that as `ProtocolError` naming the likely causes.

An `async def` body is awaited on the remote side, so it runs to completion there and can use `await` internally.

### Child processes of a call <!-- id: call-child-processes -->

> A process the body starts with `multiprocessing` or `torch.multiprocessing`, with the `spawn` or `forkserver` start method, can run a function or class the user's script defined.

cloudpickle ships what the script's `__main__` defines by value, so in the worker such a function has `__module__` `"__main__"` but the worker's own `__main__` holds no attribute of that name. Standard pickling saves a function or a class by module and name, so without help a child's target fails with `PicklingError: attribute lookup ... on __main__ failed`.

When the worker loads its first call it sets `reducer_override` on `multiprocessing.reduction.ForkingPickler`, the pickler `multiprocessing` uses for a process object, a queue and a pipe. For a function or a class whose `__module__` is `"__main__"` and which `sys.modules["__main__"]` does not hold under its qualified name, it returns `cloudpickle.loads` applied to `cloudpickle.dumps` of the object, so the child rebuilds it by value. Every other object keeps the reduction it had. The child imports cloudpickle from the runtime's environment, which includes it because letify depends on it.

The `fork` start method copies the worker's memory and pickles no target, so it needs nothing.

### Session cache <!-- id: handles -->

> `letify.session_cache(key, factory)` returns the value stored under `key` in the current session, building it with `factory()` on first use. A call always returns its value.

```python
@let.function(device=colab.G4, host=letify.remote)
def generate(prompt):
    model = letify.session_cache("model", load_model)
    return model(prompt)
```

Inside a declared function running in a runtime, `session_cache` looks `key` up in a store held by the runtime's worker process. On first use it calls the zero-argument `factory` and stores the result. The value lives until the session ends: the call ends it, or the enclosing `keep_alive` block ends it.

Each session has its own cache. Concurrent sessions each build their own value, so no result depends on which session the pool picks for a call.

The store lives in the `letify` module, which the worker imports by reference. A dict at module level in the user's script cannot do this job, because cloudpickle ships `__main__` globals by value with every call, so each call sees a fresh copy. letify is importable in the runtime because the user's environment, keyed by `uv.lock`, includes it. A worker that cannot import letify, whether the call refers to letify when it is loaded or the body imports letify while it runs, fails the call with `RemoteError` whose message says that letify is not installed in the runtime's environment and that `uv add letify` fixes it.

Concurrent first use of one key builds once: the other callers wait for that build and receive its value. A factory that raises stores nothing, so the next use tries again.

Outside a runtime, in the local process or in `Function.local()`, `session_cache` is a memo for the life of the process with the same semantics, so a body tested locally behaves the same.

On a one-shot channel every call is a fresh process. `session_cache` works within that call and keeps nothing for the next one.

A returned value always comes back to the caller. There is no declaration argument that returns a reference instead.

### Argument addressing

> Large arguments are named by the hash of their contents, so the same value travels once.

A top-level argument whose serialized size is 64 KiB or more is replaced by a `Blob` reference. The runtime is asked which digests it already holds, and only the rest is sent with `put_blob`. A later call carrying the same value sends the reference instead of the bytes.

A `bytes` argument is hashed as it is. Any other argument is pickled with protocol 5 and a `buffer_callback` through `codec.pickle_value_parts`, cloudpickle underneath rather than the standard library's `pickle.Pickler`, and the digest is taken over the pickle and then each out-of-band buffer in order, with no joined copy. The digest is blake3 with 16 byte output, or blake2b from the standard library where blake3 is missing.

A digest names its own algorithm. A blake3 digest is the 32 hexadecimal characters of the 16 byte output, unchanged, so every digest already stored in a cache, a volume or Drive stays valid. A digest computed with blake2b because blake3 is missing is `b2-` followed by the 32 hexadecimal characters of the 16 byte blake2b output. Whoever checks a digest picks the algorithm from the digest, through `codec.hasher_for`, so a worker without blake3 and a client with it agree on every blob, archive, write-back file and handoff, and no handshake is needed. A side that cannot compute the algorithm of a digest it was given, a worker without blake3 handed a blake3 digest, does not check it and trusts the sender, and a name it computes itself uses its own algorithm. A placed file is compared by the algorithm of its recorded digest, so a worker without blake3 does not report an unchanged file as an output.

cloudpickle rather than plain `pickle` because a `pickle.Pickler` writes a class or function defined in the caller's own run script as a name reference, `__main__.<name>`, and the worker's own `__main__` is not that script, so unpickling such a blob fails with `AttributeError: Can't get attribute '<name>' on <module '__main__' ...>`. cloudpickle ships such an object by value instead, the same as it already does for the call itself in `codec.dumps_call_parts`, so an argument too large to inline behaves the same as one that is not. The cost of cloudpickle's extra dispatch over plain `pickle` is in the noise: it only intercepts function, class and module objects, not the bulk of a large value, so a 256 MiB buffer or a multi-megabyte list of plain values serializes within a few percent of the same time either way, measured on this machine. There is accordingly no branch between the two picklers.

The digest of an immutable argument is cached on the `Runtime` for the life of the session, so a repeated argument is not hashed again. Immutable means a `bytes` object, or an object that supports weak references and exposes a read-only buffer, such as a NumPy array with `writeable` set to `False`. A `bytes` entry holds a reference to its object so its id cannot be reused, and at most 16 such entries are kept, least recently used first out. Any other argument is pickled and hashed on every call, because it may have changed.

The worker keeps the unpickled value of an immutable blob, so a repeated argument is not unpickled again either. For any other blob it keeps the pickle and the buffers, and unpickles a fresh copy for each call, so a call that mutates its argument does not change what the next call receives.

### Argument blobs on a persistent disk <!-- id: persistent-argument-blobs -->

> On a persistent provider an argument blob is also written under the workspace root, so a later session on the same machine receives the digest instead of the bytes.

A session whose provider is persistent, prepares a workspace root and has a persistent channel sends `{"op": "blob_dir", "path": "<workspace root>/blobs", "limit": <bytes>}` once, after the interpreter check. From then on the worker writes every blob it receives with `put_blob` to `<workspace root>/blobs/<first two hex characters>/<digest>`, before it replies. A `bytes` blob is the file as it is. Any other blob goes to `<digest>.pickle`: the eight bytes `LTFYPKL1`, one byte that is 1 for an immutable value, a big-endian 32-bit part count, a big-endian 64-bit size per part, then the pickle and each buffer in order. A file is written to a name ending in `.partial.<pid>` and renamed, so a reader never sees half a blob.

`have` reports a digest as held when it is in the worker's memory or its file exists, and sets that file's modification time to now. A call that names a blob the worker holds only on disk loads it into memory first. An ephemeral provider sends no `blob_dir`, so its worker writes nothing.

After each write the worker lists the blob directory and removes files, oldest modification time first, until their total size is at most `limit`. `limit` is 32 GiB. The file just written is never removed by its own write.

### Failure and retry

> Infrastructure failure may be retried. User code failure never is. Neither falls back to a slower path.

`RuntimeFailure` and `ProtocolError` mean the session misbehaved, so the runtime is discarded and the call is retried on a fresh one up to `retries` times. Before that, `Provider.diagnose(runtime, failure)` may replace the failure with a more specific infrastructure failure, as Elice does with `SpotPreempted`; the default returns it unchanged. A `SpotPreempted` left after the last retry is raised as it is. `RemoteError` means the shipped function raised, and it propagates with the remote traceback attached. A `ProtocolError` from a channel that broke while the worker may still be running is first handled by [Reattaching after a lost channel](#run-reattach).

A `RuntimeFailure` raised for a failed command carries `command` and `stderr`, and its message names the command and the last 40 lines of stderr. The `RuntimeLost` raised after the last retry keeps the last failure's message, `command` and `stderr`.

letify never falls back to local execution or to a slower mode when the declared one is unavailable. A silent downgrade turns a four times slowdown into a mystery.

## Sessions

> A runtime is one live session and the only object that costs money.

Everything above a runtime is declaration. Creating one is when a provider actually powers something on; shutting it down is when the charge stops.

A runtime boots in seven steps:

1. Open the channel. The worker starts on the bootstrap interpreter, `python3`.
2. Arm the lease.
3. Prepare the workspace root, as Workspace root describes: expand `~` on the runtime, create the directory, make it the worker's working directory, and point `TMPDIR` at `<workspace root>/tmp`.
4. Build the environment: restore the environment archive, or run `uv sync` in the project directory, as Environment describes.
5. Move the worker to `<project directory>/.venv/bin/python`.
6. Check the worker's interpreter version against the local one.
7. Attach volumes.

Step 3 is skipped where `prepares_workspace` is false, and steps 4 and 5 where `remote_env` is false. Both are the local provider alone: its worker is a subprocess of this process, so it keeps the working directory it was started in and already runs in the project's environment. No other provider turns either off, and no account setting can.

A boot that fails at any step shuts the runtime down before the error propagates: the channel is closed and the provider's `stop` is called, so a session, sandbox or run started for the runtime does not outlive the failure. A second start after a failed one therefore finds nothing left behind by the first.

Step 6 runs everywhere, with nothing to turn it off. cloudpickle ships a function defined in `__main__` as bytecode, which does not load across Python minor versions, so a worker whose version differs cannot run the call at all. Skipping the check only moves the failure to a place that reads as the user's bug. On the local provider the worker is this interpreter, so the check passes without a round trip. Steps 1 to 5 run on the bootstrap interpreter and use only the standard library, as Channels describes.

### Pooling

> Runtimes are pooled by instance and environment, so the second call through a declaration pays nothing for setup.

The pool key is the instance key joined with the environment key. Two declarations that agree on both share runtimes, which is why nothing has to be said for two functions on one device to reuse a session.

How many sessions may exist is the provider's inventory and nothing else. Starting one reserves the devices its instance asks for. A call that cannot reserve them waits only while a session in this process that holds that accelerator is serving a call, because that session gives its devices back when the call finishes. A session this process is still starting counts as serving the call that started it; more concurrent calls than the inventory has cards for rely on exactly this. In every other case the devices cannot be allocated, and the call raises `InsufficientDevices` at once, naming what holds them: an idle session that a `keep_alive` block is keeping, a card another process is computing on, or a request for more devices than the account declares. Waiting there would never end, because nothing letify is running would free a device. `InsufficientDevices` is not retried, since a retry asks for the same devices from the same inventory. There is no ceiling on the launcher: a number there would be a guess about hardware the provider entry already describes, and when the two disagreed the smaller would win silently.

A session is never a value the caller holds. Pooling, reuse and teardown are decided from the declaration and the `keep_alive` block around it, so there is no call that starts a session, none that returns one, and none that takes one. `Runtime` exists, and letify hands it to a provider and to a volume, but it does not appear in anything a user writes.

### Lifetime

> A session ends with the call that needed it. `with let.keep_alive():` keeps sessions for the length of a block. Nothing else decides.

1. **The call.** A session ends when the call that started it finishes. Calls that overlap in time share that span: a session released by one call while another is still running stays up for the next call that matches it, and ends when the last overlapping call finishes.
2. **A `keep_alive` block.** Inside `with let.keep_alive():` a session is not ended when its call finishes, so the next call in the block that matches its instance and environment reuses it and pays no session start, which is minutes on Colab. When the block exits, every idle session ends; one still serving a call ends when that call finishes. Blocks nest, and only the outermost exit ends anything.
3. **The lease.** The local process renews a deadline inside the session every 30 seconds, and the worker exits on its own if the deadline passes. The grace period is 300 seconds, so a brief network drop does not kill a training run. A renewal that fails because the session itself is gone, `RuntimeLost`, stops the renewer; the pool notices on its next call. Any other failure, such as a renewal reply delayed behind a large transfer, logs a warning on standard error and is retried on the next interval rather than stopping the renewer. Before that retry, the local process asks the provider whether the runtime still exists. A provider that can tell answers ended, running or unknown; Modal answers by polling the sandbox from a second adapter process, because the adapter carrying the call may be blocked. An ended runtime turns the failure into `RuntimeLost`: the renewer stops, the runtime is discarded with reason `runtime_ended`, and a call waiting on it raises `RuntimeLost` saying `the Modal sandbox ended (exit code <n>) while the call was running`, rather than waiting for a reply that cannot come, because a data connection to a sandbox that has ended can stay open with no end-of-stream. A provider that cannot tell, or a poll that itself fails, answers unknown, and the renewer retries as before. The protocol answers `lease` on the thread that reads frames rather than the one running the current call, so a renewal is not queued behind a checkpoint upload or download of any size; raising the grace period further would only lengthen how long a process that really was killed outright goes on billing, for no corresponding benefit.

Keeping is a block rather than a declaration argument because it describes a stretch of the caller's program, not a property of one function: the same function is kept in one script and not in another. A block also has a visible end, so no session outlives the code that asked for it.

Nothing is torn down by hand and nothing is torn down on a timer. There is no release call and no shutdown call on the public surface, and everything left goes at process exit.

Process exit means three things, and letify covers two of them. `atexit` runs the pool's shutdown on an ordinary return from `main` and on an uncaught exception. `SIGTERM` and `SIGHUP`, the signals a shell, a supervisor or a notebook server sends to ask a process to stop, do not run `atexit` callbacks on their own, so the launcher installs a handler for each that shuts the pool down and then invokes whatever handler was already installed, or the signal's default action when none was. The handler is installed once, on the main thread only, because `signal.signal` only works there; a launcher built on a worker thread relies on `atexit` or the lease instead. `SIGINT` is left untouched: in a notebook it is how the kernel delivers an interrupt into the user's running cell, and shutting the pool down there would end a session the user meant to keep after dismissing one `KeyboardInterrupt`.

The lease is the one exception that is not a signal handler, and it is not a timer on the work: it covers the moment a process is killed outright, which is the one moment nothing can be told to anybody. `SIGKILL`, the out of memory killer and a power cut all run no code at all, so a session that only ends when asked would never be asked.

What the lease actually does is exit the worker process, which releases the occupancy. Whether that stops the billing depends on what the provider charges for, and infrastructure cannot choose to switch itself off: something that owns it has to. So the guarantee is per provider and letify states it rather than implying one.

| Provider | What is billed | Killed local process |
|---|---|---|
| `Local` | nothing | the subprocess dies with its parent |
| `Shell`, `Tunnel` | nothing; the card is occupied | the worker exits, so the card frees |
| `Modal` | the sandbox | **guaranteed.** A deadline is set when the sandbox is created and Modal enforces it |
| `Colab` | the runtime | not guaranteed. Colab's own idle policy is what ends it |
| `Elice` | the started machine | **not guaranteed.** A started machine bills compute until something runs `eci compute vm stop` |

Where it is not guaranteed, the preferred answer is a deadline at creation time, because the platform outlives the caller. Modal takes one and letify sets it. `eci compute vm launch` documents no deadline.

Where the platform takes none, the intended bound is reconciliation: the next letify process asks the provider what is running under this project's name and ends what nothing is watching. That is not immediate, and it is **not implemented yet**, so today an Elice machine left started by a killed process bills until somebody stops it. It is listed under Known gaps.

There is no detached execution. A detached run whose remote side is preempted would lose its results, so the local process stays the owner and durability comes from checkpoints in the store.

### Status reporting

> What is running, counted rather than described, with no internal bookkeeping in it.

`Launcher.status()` answers three questions: how many sessions exist, how many are serving a call, and what each one is. `live` and `busy` are counts, and `devices` reports each provider's inventory against what is reserved, so a reader can see at a glance whether a call is waiting for a card. `runtimes` describes each session: its name, provider, accelerator, the device indices it holds, placement, whether it is busy and how long it has been idle.

Nothing internal is reported. The pool holds a guard so that a session released by one call is not ended while an overlapping call is still running, and whether that guard is currently open is a fact about the pool's implementation rather than about what is running. A field among counts that looks like a count and is actually a boolean is worse than no field, because it is read as a count.

Each runtime also reports `price_type`, as [Price type](#elice-price-type) describes, `uptime_seconds`, the `link` strategy its provider connected over and the `rtt_ms` that link measured, each `None` where there is none. `letify status` asks `usage()` only of providers with a live runtime, because a runtime is what costs money, and adds that record as `usage`.

`status()` describes this process only. A session started by a different process is not in it, since the pool lives in the process that owns it. What a machine itself is doing is a different question, answered by `letify utilization`.

## Controlling a running call <!-- id: run-control -->

> A running call can be interrupted, inspected and changed from outside, the way a local process can, without the declaration growing a handle.

A call on a remote runtime is a program running somewhere else. On a laptop the person who started a training loop can press Ctrl-C, attach a debugger or read a variable; letify gives the same reach to a call, so a run that turns out to save no checkpoint can still be saved. None of this adds a value to user code: a call is addressed from the command line by a run id, the way a local process is addressed by its pid, and the session lifetime in [Lifetime](#lifetime) is unchanged.

### Run ids and the registry

Every call on a runtime gets a run id, 12 lowercase hex characters, when it is sent. The owning process writes `~/.letify/runs/<run id>.json` before the call is sent and removes it when the call returns or raises. The record holds `run`, `function` (the qualified name), `runtime`, `provider` (the account alias), `accelerator` (the instance's accelerator name, or null), `started_at` (Unix seconds), `pid` (the owning process) and `socket`, the owner's control socket. The directory is created with mode 0700 and each file with mode 0600.

Each owning process listens on one Unix socket, `~/.letify/runs/<pid>.sock`, created on the first call and removed at exit. A command reaches a run by reading its record and connecting to that socket; the owner forwards the request to the runtime over the call's own channel. When `~/.letify/runs/<pid>.sock` would exceed 100 bytes, below the limit of a Unix socket path (107 bytes on Linux, 103 on macOS), the socket is created as `run-<pid>.sock` in the SSH control directory of [Declared filesystem paths](#declared-paths) instead. When that path also exceeds 100 bytes, which happens with a deep `LETIFY_HOME` and no `XDG_RUNTIME_DIR`, the socket is created as `run-<h>-<pid>.sock` in `letify-<uid>` below the system temporary directory, where `<h>` is the first 12 hex characters of the SHA-256 of the preferred path. That directory is mode 0700, owned by the user, and not a symbolic link; it is refused otherwise. It is created only when it is the path chosen: when that path also exceeds 100 bytes, which happens with a deep system temporary directory, nothing is created there and the socket is instead created as `~/.letify/runs/<pid>.sock` and reached through `/proc/self/fd/<n>`, a descriptor of its directory, the way the worker's door is in [Taking over a running call](#run-takeover). The owner and every command connect the same way. Where `/proc` is missing, the owner reports that runs cannot be controlled. In every case `socket` in the record names the path actually bound, and the socket is removed at exit. A record whose `pid` no longer exists is stale: it is removed when read and the run is reported as not found. On Windows there is no control socket, and the commands below say so.

The request travels as one JSON object per line on the socket and the answer as one JSON object per line, so a tool that is not letify can drive it.

### Commands

Every command takes `--json`, which prints one JSON object instead of text. The exit status is 0 on success, 2 for a usage error, 3 when the run is not found, and 1 for any other failure.

- `letify runs` lists the live runs of this machine: run id, function, runtime, provider, age and owner pid.
- `letify interrupt <run>` raises `KeyboardInterrupt` in the call's body on the runtime, in the thread that runs it, as Ctrl-C does in a local process. The body's `except` and `finally` blocks run, so the call ends the way an interrupted local function ends: its outputs are written back as for any call that raises, and the caller sees the exception. A body that catches it keeps running.
- `letify exec <run> CODE` or `letify exec <run> -f FILE` runs Python source inside the worker process, on a thread of its own, while the body keeps running. The source sees these names:
  - `frame`, the innermost frame of the body's thread whose code is not in the standard library, site-packages or letify, so it is the user's own loop;
  - `frames`, every such frame from the outermost to the innermost;
  - `L`, a mapping over `frame.f_locals` that records the names the source assigns, so the answer can say whether each was applied, and `G`, `frame.f_globals`.

  When the source is a single expression the answer carries the `repr` of its value. The answer always carries what the source printed on stdout and stderr, and a traceback when it raised. `--timeout S`, 60 by default, bounds the wait for the answer, not the thread. The body is not paused, so the source sees the body's objects as they are while it runs. Mutating an object, such as `L["config"].save_every = 100`, reaches the running loop on every Python. Assigning a name, such as `L["save_every"] = 100`, reaches the running frame only on Python 3.13 and later, where `f_locals` writes through; on an earlier Python the answer lists the assigned names and says that they were not applied. A file written by the source lives on the runtime: calling `letify.stash(name, path)` in the source moves it to the Drive store, as from the body, so a checkpoint can be rescued from a runtime that may not survive.

A command against a run on a provider whose worker has no persistent channel, the one-shot channels, fails with `UnsupportedMode` naming the provider.

### Taking over a running call <!-- id: run-takeover -->

> `letify takeover <run>` makes the process that runs it the owner of a running call and its session, so a training run outlives a stuck or dying owner without anything outliving its owner.

A call has exactly one owner at a time, and the session still ends with the call that needed it. Taking over moves that ownership to another process; it does not let a call run with no owner. The new owner renews the lease, receives the body's output and the call's result, writes the call's outputs back, and ends the session when the call ends, as the first owner would have.

1. **The registry keeps an orphan.** The record also holds `project`, the project root the call was sent from, and `lease_deadline`, the Unix time at which the runtime's lease ends unless renewed, rewritten at each renewal. It also holds what a second process needs to reach the call and finish it: `door`, the path of the worker's socket below; `config`, the project `config.toml` that names the account; and `call_dir`, `blobs` and `outputs`, the runtime paths and the output locations to write back, each location stored relative to `project` when it lies inside it. No secret is among them. A record whose owner pid is gone is no longer removed when read while its `lease_deadline` is in the future: `letify runs` lists it with `owner` `gone` and the seconds left, and it can be taken over. After the deadline it is removed as stale.
2. **The worker keeps a second door.** While a call runs, the worker listens on a Unix socket on the runtime, `<workspace root>/.letify/run-<run id>.sock`, mode 0600. When that path is longer than 100 bytes, the limit of a Unix socket address, the worker and the relay reach the socket through `/proc/self/fd/<n>`, a descriptor of its directory, so it stays at that path; where `/proc` is missing the worker reports that the run has no second door. A channel that closes while a call runs, with no shutdown frame before it, does not end the worker: the body keeps running until the lease deadline passes. A shutdown frame is different: it is the owner ending the run on purpose, as [A deliberate shutdown](#run-shutdown) describes. Output the body makes while no channel is open is kept, the last 256 KiB per stream, and is sent to the next owner first. A body that returns while no channel is open keeps its result for a new owner until the lease deadline; on a provider with no lease the worker ends then, as before.
3. **The new owner connects.** `letify takeover <run>` reads the record, opens a channel to the same runtime through the record's provider and runtime name, and starts a relay to that socket instead of a new worker. It then sends `adopt` with the run id. The worker answers once with the call's state, which is `running` or `finished`, and from then on sends the call's output and its reply on the new channel, the reply as the last piece of the same answer. The old channel, if still open, is told `moved` on the call's stream, after the worker has switched the call's output to the new channel, so everything the body prints once the old owner knows of the move reaches the new owner. It answers every later request on it with `moved`. A door takes one connection at a time and no request but `adopt` before it, and a second owner can adopt after the first one's connection has closed. The adoption is atomic with respect to the old channel: if the old channel closes while the adoption is under way, the worker decides what that close means only after the adoption has finished, sees that the call has moved, and does nothing. The new owner's channel is then never marked as having lost its input, and no exit hook runs for the close.
4. **The old owner lets go.** When the old owner is alive, takeover first asks it through its control socket to release the run. Its waiting call raises `OwnershipMoved` naming the run and the new owner's pid, it stops renewing that runtime's lease, and it drops the runtime from its pool without stopping it. A `keep_alive` block in the old owner no longer holds that session. An old owner that does not answer within 5 s is treated as gone.
5. **The call ends at the new owner.** `letify takeover` prints the body's output as it arrives. When the call returns it prints the `repr` of the value, or with `--result PATH` writes the value with pickle to `PATH`, and exits 0. When the body raises it prints the traceback and exits 1. With `--json` the last line is one object with `run`, `ok`, `value_repr` or `error`, and `result_path`. The call's outputs are written back under the record's `project`, not the current directory. The session is then ended.
6. **The same from Python.** `letify.takeover(run)` does the same in the calling process and returns the value or raises the body's exception, as a call does. It holds no handle: it returns once the call has ended and the session is gone. A darkpyonix kernel uses this to adopt a run started elsewhere.

On an account with `link = "letify-link"` the record names the session's endpoint and the new owner opens its own session to it, as [Sidecar interface](#link-sidecar) item 7 says; the old owner's session needs no release beyond the one above. A provider whose runtime cannot be reached by a second process refuses with `UnsupportedMode` naming it. On the `Local` provider the runtime is this machine, so the new owner connects to the socket directly, but the worker is a child of the owning process and dies with it: a `Local` run can be taken over only from an owner that is still alive.

### Reattaching after a lost channel <!-- id: run-reattach -->

> An owner whose channel to a running call broke reopens a channel to the same worker and adopts its own run, so a dropped connection does not cost the call.

The worker outlives a channel that closes without a shutdown frame, as [Taking over a running call](#run-takeover) describes. The owner uses that itself before it discards the session.

1. **What counts as a lost channel.** A persistent-channel call raises `ProtocolError`, the stream ended with no reply, and all of these hold:
   - the channel's local process has not exited, or exited with status 255 (ssh could not keep the link) or by a signal. Any other exit status, including 0, is the worker's own end, and the call is not reattached;
   - the runtime has a lease whose `deadline` is more than `MARGIN_S` (10 s) in the future;
   - the run's record names a `door`;
   - `Provider.runtime_state` does not say `ended`, and `Provider.diagnose` returns the failure unchanged.

   `RuntimeLost` (including `SpotPreempted`), `RuntimeFailure` (including a call that exceeded its `timeout`), `RemoteError` and a provider that raises `UnsupportedMode` from `attach_channel` are never reattached. They take the path of [Failure and retry](#failure-and-retry).
2. **Attempts.** The owner stops renewing the lease on the dead channel, waits 5, 10, 20, then 40 s before each attempt (40 s for every attempt after the fourth, at most 8 attempts), and gives up when the next wait plus `MARGIN_S` would pass the lease deadline. Each attempt builds a channel with `Provider.attach_channel`, starts it and sends `adopt` for the run id, exactly as `letify takeover` does, and the body's `timeout` keeps counting from the first send.
3. **On success.** The runtime's channel becomes the new one, which keeps the old channel's output setting. The lease is armed again over it, and the call goes on waiting for its reply. The output the call made reaches this process in order and once, whatever the lost channel had carried: `adopt` names, per stream, how many bytes of the call's output this process has received (`have`), and the worker replays the rest from its history before anything newer. A byte the worker wrote into the broken link but this process never read is therefore replayed, and one it did read is not. The worker keeps the last 256 KiB (`_BACKLOG_BYTES`) of each stream for the call, and a `have` older than that replays the whole history. An `adopt` with no `have`, as `letify takeover` sends, replays only the output no channel could take. The call's value, its raised exception and its written-back outputs are those of the original call. The body is not run again. A channel lost again is reattached again under the same limits. As after a takeover, the session ends when the reattached call returns, even inside `keep_alive`.
4. **Messages.** Before each attempt the owner prints to standard error `letify: lost the channel to <runtime> during <run>; reattaching (attempt <n>)`, and on success `letify: reattached to <run> on <runtime>`.
5. **When it gives up.** The old channel is closed without a shutdown frame, and the original failure takes the path of [Failure and retry](#failure-and-retry): the runtime is discarded and the call is retried on a fresh one under `retries`. A failure of the user's code is never retried, as before.

Only `Runtime.call` reattaches. A `host="local"` call runs its body in this process, so there is no remote body to reattach to.

### A deliberate shutdown <!-- id: run-shutdown -->

> A shutdown frame from the channel that owns a running call ends the body and the worker, because a lost owner can be replaced and an owner that left on purpose cannot.

`Pool.shutdown`, a session ending and a process exiting normally close a persistent channel by sending a shutdown frame before closing its input. The worker tells that from a lost owner:

1. **A shutdown frame on the owning channel while a body runs** runs the exit hooks with the reason "the owner shut down", then ends the process with status 128 + `SIGTERM`, as a received `SIGTERM` does. No lease wait and no takeover follow. Before it exits, the worker ends the processes the body started (data loader workers, subprocesses). It builds the tree of descendants of its own pid from `/proc/<pid>/stat`, sends each `SIGTERM`, waits up to 5 s (`CHILD_GRACE_S`) for them to end, and sends `SIGKILL` to the survivors. The tree is walked rather than the process group, because a worker started over SSH is usually not a group leader (the remote shell leads the session). Where `/proc` is missing, the worker sends `SIGTERM` to its process group only when it leads that group, and signals no one else.
2. **End of input without a shutdown frame** keeps the behaviour of [Taking over a running call](#run-takeover): the body runs on until the lease deadline.
3. **A shutdown frame while no body runs** ends the worker, as before.
4. **A shutdown frame on a channel the call moved away from** does not end the call. The channel that gave the call up closes with `detach`, which sends no shutdown frame, and a shutdown that does arrive on it is ignored.

### Ctrl-C in the owning process

The first `KeyboardInterrupt` that reaches a thread waiting for a call's reply sends the same interrupt as `letify interrupt` and keeps waiting, so the body's handlers run and the outputs come back before the call raises. The waiting thread prints `letify: interrupting <run>; press Ctrl-C again to stop waiting`. A second `KeyboardInterrupt` during that wait stops waiting at once and propagates, as before this section existed. No signal handler is installed for this, so a notebook kernel's interrupt behaves the same way.

### Exit hooks

`letify.on_exit(fn)`, called inside a body, registers `fn` to run when the worker is about to end while that body is still running, for a reason other than the body returning or raising. The reasons are the worker receiving `SIGTERM` (a preempted session, a provider stopping it), the lease deadline passing, the channel closing while a call runs, and the owner shutting down. Hooks run in the reverse order of registration, each at most once, on the body's process, with 120 s in total; a hook that raises is reported on stderr and the next one runs. Hooks registered by a call are dropped when that call ends. `SIGKILL`, the out of memory killer and a power cut run no code at all, so no hook runs for them; checkpoints are what covers those.

Outside a body, `letify.on_exit` raises `UnsupportedMode`, because a local process has `atexit` already.

## Storage

> A volume is a content addressed blob store on whichever backend a provider has. Each provider holds one volume per project, filled automatically from what a call uses, so a declaration never names one.

Attaching a volume to an ephemeral provider moves the environment archive and the model cache into storage that outlives the runtime. A twenty gigabyte cache takes about 27 minutes to pull from a lab server over a 100 Mbit/s link, three to five minutes from the Hugging Face hub, and 40 to 60 seconds from a bucket inside the same infrastructure as the runtime. That difference is billed as GPU time.

### Content addressed layout

> Blobs are immutable and named by their hash. Mutable names live in a separate, tiny namespace of refs.

```
blobs/<first two hex characters>/<digest>
refs/<name>
```

Immutability buys two things. Concurrent writers cannot conflict, because different contents get different names, where a two way synchronization loses one writer's changes to the other. And nothing is verified twice, because holding a digest is proof of holding the contents.

Refs carry the mutable part, in the way Git keeps branch names apart from objects. A ref is a few dozen bytes, so a last writer wins race on one is harmless and both blobs survive it. letify reserves `env/<env key>-<platform>` for environment archives; nothing else is written there. Project data needs no ref, because a call carries its own manifest.

### Blob granularity

> The unit of a blob is a decision. Large files stand alone; trees of small files are packed.

A model shard is already large, so one file is one blob. An environment is tens of thousands of small files, so the whole tree is packed into one archive keyed by the environment key and the runtime's platform. That is where the speedup is: tens of thousands of round trips become one.

A content addressed store does not by itself reduce the bytes of a first transfer. What it improves is the metadata exchange, which becomes a single manifest read instead of one request per file, and every repeat transfer, which is skipped by name. Neither it nor a synchronization tool sends deltas within a changed file.

Extraction checks every member's path against the destination before unpacking, so an archive cannot write outside it. An environment archive is extracted with Python's `tar` filter rather than the `data` filter, because a `.venv` links its interpreter by absolute path and the `data` filter refuses such a link.

### Materializing into a runtime

> The runtime pulls a volume straight from the backend, using a short-lived credential borrowed from the local machine. Bytes never pass through the local process on the way in.

A volume holds a copy of the local project's environment and data, so its purpose is to make a new runtime start as if it were the local machine. That copy is only useful if it arrives fast, and the fast path is the backend's own network: a Colab runtime reading a Cloud Storage bucket is a transfer inside Google's infrastructure. Routing the bytes through the local process would cap every session start at the user's uplink.

The local machine writes to the backend directly as well. It does not relay through a runtime, because that adds a hop that is still bounded by the same uplink and spends billed runtime time.

No credential is stored on the remote side. For each materialization the local process derives a short-lived access token from its own login, scoped to reading the volume's prefix where the backend supports scoping, and sends it over the channel. The worker keeps it in memory only, never on disk or in the environment of user code, and drops it when the pull finishes. A backend that has no network path from the runtime, such as `filesystem` on a machine the local process can reach but the runtime cannot, falls back to writing through the channel.

A backend offers a pull by answering with a URL and the request headers that read one blob. The local process sends them in one `pull` request naming the destination path and whether to unpack it in the volume directory. The worker streams the response to the path, unpacks it when asked, and discards the request, headers included, before it reads the next one. `gcs` offers a pull. `filesystem` and `modal` do not, so they write through the channel. A one-shot channel runs a standard-library download command for `pull`, on the bootstrap interpreter before an environment exists and on the selected interpreter afterwards. Its bytes go straight from the backend to the runtime too. The command streams to a partial file, renames the completed file, unpacks with the same tar filters as the worker, and returns only the path and byte count. Its process exits after the pull, retaining no token. A failed command fails the boot instead of relaying the blob through the client.

The `gcs` read token is downscoped with a Credential Access Boundary: the local token is exchanged at `https://sts.googleapis.com/v1/token` for one that holds `roles/storage.objectViewer` on the volume's bucket only, with an availability condition restricting it to object names under the volume's prefix. A volume option `sts_endpoint` points the exchange elsewhere. A failed exchange raises `RuntimeFailure` rather than sending the unscoped token.

The environment archive is automatic on an ephemeral provider, including when the declaration names no volumes. Explicit volumes retain precedence. Without explicit volumes, the account's existing `bucket`, `bucket_prefix`, `bucket_endpoint` and `sts_endpoint` select the same GCS backend as project data. Without a bucket, letify uses a filesystem store at `~/.letify/cache/storage/environments/<provider kind>/<account alias>` on the local machine, the `~/.letify/cache/storage/<name>` row of Local machine with the name `environments`, so it falls back to an existing `~/.cache/letify/environments` from an earlier install rather than abandoning the archives already there. A bucket is required only for a direct runtime pull that avoids the local uplink; letify does not create a bucket or require a new setting. The local store survives VM replacement but every restore crosses the client link. The first session that runs `uv sync` for an environment packs its project directory, `.venv` included, into its first explicit or automatic volume under `env/<env key>-<platform>`. `<platform>` is the runtime's `sys.platform` and `platform.machine()` joined by a hyphen, for example `linux-x86_64`, and the env key includes the interpreter's major.minor version. Every later session on the provider with the same key and platform pulls that archive and unpacks it into the project directory's parent instead of syncing. Publishing follows a successful interpreter switch and version check, so a failed environment boot does not publish an archive. A restored interpreter that fails validation causes a sync and replaces the ref. The cache is an optimization, so letify checks that it is one before paying for it, from numbers it already has rather than from a guess.

After a sync letify knows two things: how long the build took, and the size of the project directory
it would pack. It packs only when moving that many bytes over the link it just measured would take
less time than the build did. The archive is smaller than the directory, so the comparison
overstates the transfer and errs toward building, which is the cheaper of the two to get wrong. The
ref records the build seconds beside the archive.

With no measured rate for the link, letify packs a directory of any size when the archive streams,
and says `letify: <runtime>: caching the environment, <size> GB` first. The archive streams when the
first volume's store keeps blobs as files (the filesystem backend, which the automatic environment
store uses) and the channel is persistent. Both directions then move the archive in pieces and
neither side holds it whole:

- Pack: the worker op `pack_blob` writes the same tar.gz as `pack_dir`, with the same member rules,
  into a staging directory beside the project directory while hashing the bytes it writes. It
  returns `{"digest", "size", "dir"}`. The client receives the file with the stream a write-back
  uses, checks the digest as the pieces arrive into a scratch file beside the store, and renames it
  into the store with `Store.adopt_file`. The staging directory is removed afterwards. The digest
  is the store's content digest (blake3 truncated to 16 bytes, or `b2-` and blake2b where the worker has no blake3), and the client checks it with the algorithm the digest names.
- Restore: a blob of more than one piece (8 MiB) that the store holds as a file is sent with
  `data_put` pieces into a staging directory beside the destination, then moved into place and
  unpacked by the worker op `place_blob`. Smaller blobs, and any blob from a store that does not
  keep files, go as one `put_file` payload.

With no measured rate and a store that does not stream (the GCS backend) or a channel that is not
persistent, letify packs only when the directory is at most 1 GiB, and says why when it declines,
because that pack moves the archive as one payload that the worker and the client each hold whole.
Measured: a 7.2 GB Modal environment sat in that whole-payload pack for over 30 minutes while the
session billed, and a Kaggle session restoring a 3.0 GB archive held whole took 540 s. A streamed
transfer ran at 85 to 88 MiB/s. A bucket would need a resumable upload to stream.

A later session restores only when the archive's size over the link measured for that session would
take less than the recorded build. Otherwise it syncs, and says why:
`letify: <runtime>: syncing rather than restoring, because 3.0 GB over 13.6 MiB/s is 210 s against a
34 s build`. A session that has no measured rate for its link restores, because the archive is the
only thing it can compare against nothing.

An archive with no build recorded beside it is not restored either, and letify says
`letify: <runtime>: syncing rather than restoring, because the archive carries no build time to
compare against`. Such an archive was written before letify recorded the build, so it is exactly
the kind this rule exists to catch, and the session that syncs instead both records the build and
decides afresh whether the archive is worth keeping. The cost of that is one sync; the cost of
trusting it is the transfer this rule was measured to avoid.

A failure to cache the environment through the client's own store at boot, the pack, the stream back or the store write, never fails the session: it says `letify: <runtime>: not caching the environment (<reason>)` and the session goes on, the same as a failed pack on the workspace root.

Packing is said, because it is a step that can take minutes and had nothing reporting it:
`letify: <runtime>: caching the environment, 2.1 GB`. Skipping it is said too, because it is a
decision letify made rather than a thing that did not
happen: `letify: <runtime>: not caching the environment, because 9.4 GB over 13.6 MiB/s is 659 s
against a 34 s build`.

This rule exists because the cache was measured costing 15 to 18 times what it saved. On a Kaggle T4
with a 33 package lock carrying torch, 3.3 GB of wheels, `uv sync` took 29 to 34 s, packing the
environment and pulling the 3.0 GB archive to the client took about 890 s, and pushing it back on a
later session took 540 s over a 13.6 MiB/s punched link. A provider whose own bandwidth to PyPI is
better than the client's uplink is the normal case for a notebook provider, not the exception.

A volume's files on a runtime live in its volume directory, `<workspace root>/volumes/<volume name>`. A blob materialized without a named destination is written to `<volume directory>/blobs/<first two hex characters>/<digest>`. The volume option `mount` names another directory for one volume; nothing else sets it. A restored `.venv/bin/python` that does not start is treated as no archive, and the session syncs. Nothing in the public surface names this step.

### Read-only model caches <!-- id: readonly-model-cache -->

> A model cache can use existing volume blobs today; automatic Hugging Face tree reuse is a follow-up requiring an immutable file manifest.

A user can store model shard files in a volume and materialize them into the runtime without downloading them again from their origin. A new ephemeral VM still transfers the files from the volume and loads weights into host and device memory. Environment archives contain neither the user's home Hugging Face cache nor loaded GPU state.

The follow-up design stores each model shard as one content addressed blob and publishes a manifest mapping relative paths and symlink targets to digests under a model revision ref. A declared read-only tree is materialized before the body runs, and `HF_HOME` names that tree through `Env.vars`. A snapshot is published only after the download is complete; partial files and locks are excluded. The manifest validates paths and retains Hugging Face's snapshot-to-blob links inside the tree. Concurrent readers share immutable blobs. An unconfigured bucket uses the local store and pays the client uplink on every new VM. Automatic discovery of user caches is excluded: mutable download state, revision selection and symlink handling require their own tests and declaration contract. This follow-up is separate from automatic environment reuse.

### Volumes on a persistent runtime <!-- id: persistent-volumes -->

> On a persistent provider the volume directory under the workspace root is the runtime's copy of the volume. A file is sent only when that copy does not already hold its digest, and no environment archive is packed or restored, except on the workspace root as below.

A persistent runtime keeps `<workspace root>/volumes/<volume name>` between sessions, so a later session already holds what an earlier one received. The volume directory holds a manifest, `.letify-manifest.json`, mapping each materialized destination path to the digest, size in bytes and modification time in nanoseconds it had when it was written.

Before a blob is written to a destination that is not unpacked, the local process asks the runtime for that manifest entry. When the entry names the same digest and the file on disk still has the recorded size and modification time, nothing is sent. Otherwise the blob is written as Materializing into a runtime describes, and the entry is recorded. A file changed on the runtime by anything other than letify fails the size or time comparison and is sent again. The manifest is replaced atomically, so a session that reads it while another writes sees one version or the other, and at worst sends a file twice.

A persistent provider builds its environment with `uv sync` in `<workspace root>/project/<env key>` every session, and never packs the project directory into a volume or unpacks an archive from one. A sync over an existing `.venv` checks it and installs nothing, so it is faster than any archive transfer, and the `.venv` is already on the disk the archive would be unpacked to.

That holds only while the project directory is under the workspace root. A provider that keeps its workspace root and builds the `.venv` elsewhere keeps the environment archive on that workspace root, not in a store and never through the client. Modal is that provider: its workspace root is a Modal volume that outlives every sandbox, and its `env_root` is the sandbox's own disk, chosen because a cold import from the volume reads thousands of small files over the network.

The archive is `<workspace root>/env-archives/<env key>-<platform>.tar`, uncompressed. Measured on a Modal T4 with a 5.5 GB project directory of 33 packages including torch:

| Step | Time |
|---|---|
| `uv sync` build | 216 s |
| pack through the client's filesystem store | about 700 s |
| restore through the client's filesystem store | 727 s |
| `tar -cf` to the volume, uncompressed | 70.8 s |
| `tar -xf` from the volume, uncompressed | 31.9 s |
| `tar.gz` to the volume | 240.1 s, gzip is CPU bound |
| `tar.gz` from the volume | 39.8 s, 3.0 GB |

The client's inbound link is the weak one, so the store path is slower than the build in both directions. Compression costs more than it saves on the volume, so the archive is not compressed.

After a successful sync and interpreter check, the runtime says `caching the environment on the workspace root, <size>`, runs tar from the project directory's parent into a temporary name beside the destination, and renames it into place, so a concurrent session never reads a half written archive. The temporary name carries 16 random hex digits, `<archive>.<hex>.partial`, not the process id, because every Modal sandbox runs its worker under the same small pid, so two sessions packing the same environment at once wrote one file and one of them failed with tar exit status 2. A pack that fails for any reason removes its temporary file, says `letify: <runtime>: not caching the environment on the workspace root (<reason>)`, and the session goes on: the environment is already built and checked, so a failed cache never fails the session or its call. Nothing is sent to the client, and no measured rate gates the pack, because the transfer stays inside the provider.

At the start of `install_env`, when that archive exists on the runtime, the runtime says `restoring the environment from the workspace root`, extracts it into the project directory's parent, and validates the interpreter with the same check an archive restore uses. The restore refuses a member whose path escapes the destination and allows the absolute symlinks a `.venv` needs. A directory an earlier session left under the same name is removed first. When validation fails, the runtime removes the extracted tree, syncs, and replaces the archive. `Runtime.env_source` is `"workspace"` after this restore. This path is taken before and instead of the store path, and such a provider never uses the client store or the bucket store for its environment.

A session sees the archive only once the volume shows it, which is not at once on Modal: a session started right after the one that packed rebuilt and packed again, and a session started a few minutes later restored and its whole call took 44.2 s, against 106.6 s and 183.8 s for the two that built. The rebuild that follows such a miss is not wasted work so much as repeated work, and it leaves the same archive behind.

An ephemeral provider keeps the behaviour of Materializing into a runtime: every file is sent each session, and the environment archive is packed and restored.

Nothing hands a session to the caller. There is no call that returns one, no argument that takes one, and no way to hold the wrong one, because which session serves a call is the pool's answer to work out from the declaration.

### Project data <!-- id: project-data -->

> A call's data is found in the call itself. Every local `pathlib.Path` the function reaches is sent as content addressed file blobs, only the blobs the runtime or the account's bucket lacks travel, and the body sees a path on the runtime with the same layout. The call is sent once the first wave of a send order derived from the call is placed, and the rest of the dataset arrives in the background while the call runs. What the body writes into a detected directory or a path that did not exist comes back to the local path when the call returns. The runtime's file blob cache is kept within a byte budget.

The declared function is sent with cloudpickle, which serializes its closure variables, the globals it references, its default arguments and the call's arguments. letify's pickler intercepts every `os.PathLike` among them through `reducer_override`. Nothing is declared: the function's own references are the declaration.

A provider whose runtime is this machine, which is `Local`, does not stage data. Data in place describes it, and the rest of this section describes every other provider.

Detection runs on a persistent channel only. A one-shot channel has no worker to hold a cache, so its paths travel as plain paths. A Kaggle account with a registered session has a persistent channel, so a call to one carries its project data like any other provider's does.

#### Which paths are data <!-- id: project-data-detection -->

A path is project data when all of these hold at call time:

1. `os.fspath` gives a `str`, and it names an existing regular file or directory on the local machine, or nothing at all.
2. Its resolved form is inside an allowed root. The allowed roots are the project root, which is the nearest directory upward from the working directory holding a `pyproject.toml` or the working directory when there is none, and each entry of `[tool.letify] data_roots` in that `pyproject.toml`, relative to the root.
3. It is not the project root itself nor a directory above it, because a path such as `Path(__file__).parent` names the code and its `.venv`, not data.

A detected path that exists is an input. A detected directory and a detected path that does not exist are also output locations, which Writing back describes. An existing file is an input only.

Any other path is pickled unchanged, so the body receives the local path as it was. Only `os.PathLike` objects are detected. A string that happens to name a local file is left alone, because no rule tells a path from any other string.

One other path is refused rather than pickled unchanged: an `os.PathLike` naming a file or directory that exists on this machine and lies outside every allowed root. Passing it on leaves the body reading a path that is not there, which fails as `FileNotFoundError` on the runtime and names neither the cause nor the rule, and on a runtime where something does sit at that path it reads the wrong bytes instead. So the call raises `ValueError` before it is sent:

```
<path> is outside the roots letify may send data from. The project root is <root>. Add its
directory to [tool.letify] data_roots in <root>/pyproject.toml, or move the file inside the root.
```

A path that exists here and is inside a root is data; a path that does not exist here is a runtime path and still travels unchanged, because that is how a body is told where to write.

A directory is walked without following symbolic links to directories. Regular files and symbolic links to regular files are included. Entries named `.git`, `.venv` and `__pycache__` are skipped.

#### Data in place <!-- id: project-data-in-place -->

A provider whose runtime shares this machine's file system passes a call's paths through unchanged: the body reads and writes the user's own files, exactly as a local run does. The class attribute `Provider.shares_filesystem` is `False` by default and `True` on `Local`, whose worker is a subprocess of this process and so sees the same disk and the same working directory.

For such a provider a call has no call directory, no placement from the runtime blob cache, no upload, no background write-back and no final write-back, and nothing is removed afterwards. Every `os.PathLike` is pickled as it was passed, so an absolute path stays that path and a relative path resolves against the working directory the worker inherited, which is the one a local run would use. The refusal of a path outside the allowed roots does not apply, because nothing is sent. The body's writes land at the real path as they happen, so a file is there while the body is still running, and a call that raises or is stopped by a signal keeps what it had written. The call prints no `letify: data` line, because no transfer took place. The sections below, Digests and the digest cache through Writing back, describe the staging that every provider with `shares_filesystem` false performs.

#### Digests and the digest cache <!-- id: project-data-digests -->

Each file is one blob, named by the blake3 digest of its contents with 16 byte output, the digest of Argument addressing. A file of 64 MiB or more is hashed through a memory map with blake3's multithreaded update. A directory is a manifest: a list of relative POSIX path, digest and size per file, sorted by path.

The local digest cache is `~/.letify/cache/digests.json`. An entry is keyed by the resolved path and holds size, modification time in nanoseconds, inode and digest. A file whose four stat fields match its entry is not read again. The file is replaced atomically after a call that added or changed an entry. If `~/.cache/letify/digests.json` exists from an earlier install, it is read as a fallback.

#### Several connections at once <!-- id: parallel-placement -->

> A large blob is split across several connections, because one TCP connection over a long path carries a fraction of what the path will carry.

A single TCP connection at a long round trip is limited by its window and by how it reacts to loss, not by the path. Measured from a Colab runtime to a machine in Korea at 138 ms, one connection carried 5.5 MiB/s and five independent connections carried 26.0 MiB/s together, which is near what that runtime could push to a nearby endpoint at all. The path was never the limit; the single connection was.

So a blob above `transfer_parallel_mib`, 64 MiB by default, on a link whose measured round trip is at least `transfer_parallel_rtt_ms`, 20 ms by default, is sent over `transfer_streams` connections, 4 by default. An account sets any of the three, and `transfer_streams = 1` keeps the single stream.

The round trip is a condition because the gain depends on it. A single stream is window limited only when the window takes a long time to fill, so on a short link it already carries everything the link will carry and the extra connections are pure cost. Measured to a lab server over forward SSH at 0.25 ms, 256 MiB went at 36.1 MiB/s on one stream and 33.5 MiB/s on four, about 7% worse, which is the cost of opening the channels and their worker processes. The link reports what the probe measured, and a link with no measurement, such as a provider fallback, is treated as short and keeps one stream. A provider whose channel is not a connection it can open more of keeps one stream too: Modal's sandbox reads and writes through its own API, and a Kaggle session that never punched is carried by a kernel bridge, so neither has a second connection to offer. A Kaggle session that did punch is reached over SSH and does: each transfer stream asks the link for its own SSH command, which lands on a local forwarding port of its own and so makes the link punch again.

The connections carry different blobs at the same time as well as different ranges of one, because a
call whose blobs are each under the split threshold would otherwise send them one after another and
reach one connection's ceiling however many files it has. Measured on a Kaggle runtime at a 190 ms
round trip, 20 files of 10 MB each went at 5.0 MiB/s on one connection, which is the 0.9 MiB window
over that round trip. So the sender runs `transfer_streams` senders over the pool rather than one, and
the condition for using more than one connection is the link's round trip alone: the size threshold
decides whether one blob is split, not whether blobs may overlap. A blob the worker asked for by
`data_want` still goes next, because the queue is reordered before a sender takes from it.

The connections are opened once per call and reused by every blob of it, not opened and closed per
blob. A call that sends a hundred blobs over a punched link paid a hundred rounds of punching when
each blob opened its own, which is both the cost the estimate below weighs and a hundred chances for
a punch to be refused. They are closed when the call's transfer ends.

Reuse is what makes the cost worth paying, so the estimate charges it only while the connections are
not yet open. The first blob large enough to want them pays the punch and weighs it; every blob after
it finds them open and weighs nothing, so a blob under the size threshold still goes on one
connection, but a call's second large blob is split whenever splitting is faster at all.

A connection that costs something to open has to pay for itself, so a provider reports `transfer_connection_cost_s`, the seconds one more connection takes. It is 0 for a provider that dials an address, and about 10 for one reached by a hole punch, because that is what a punch measures. It is 0 on an account with `link = "letify-link"` whatever else is set, because one more connection is one more stream of the open session and punches nothing; there the round trip and the rate are the ones the session measured, the smallest `srtt_ms` and the largest `probe_rate` of its `paths`. The streams are opened only when the transfer is expected to finish sooner with them: the estimate uses the probe's upload rate, assumes the streams scale and that their connections are opened at the same time, and keeps one stream when `size / (rate x streams) + cost` is not less than `size / rate`. A measured case: a Kaggle runtime at a 44.7 ms round trip carried 128 MiB at 21.0 MiB/s on one stream and 9.5 MiB/s on four, 2.2 times worse, because three more punches cost more than the transfer saved. The same account at a 193 ms round trip carried 1.57 MiB/s on one raw SSH connection and 6.10 MiB/s on four, so the gain is real where the link is slow enough and the blob large enough for it to be worth 10 s.

The connections have to be real ones. Every SSH command letify builds carries `ControlMaster=auto`, which multiplexes further sessions onto the first connection, so opening more channels that way would add streams inside one TCP connection and gain nothing. A transfer channel therefore sets `ControlPath=none` and `ControlMaster=no`, and a punched link gives each its own socket, so each transfer channel is its own kernel connection. A punched link holds the spare sockets of its punch, `PUNCH_SOCKETS` of them in all, [Rendezvous](#rendezvous), and hands one to each SSH command before it redials. The worker channel and the first transfer channels therefore cost no rendezvous, and `transfer_connection_cost_s` applies only to the streams beyond the spares: with `k` spares still unused and `s` streams wanted, `s - 1 - k` punches are needed, and when that is above 0 the estimate adds the cost once (the punches run at the same time), otherwise it adds 0. The link reports `k` as `spare_connections()`, which is 0 for every link but a punched one.

The worker's `data_put` appends to one handle per digest and hashes as it goes, which assumes the pieces arrive in order on one stream. Parallel senders cannot use it, so they use two other requests:

| Request | Does |
|---|---|
| `data_put_at` | writes one piece at `offset` into the partial file for `digest`, creating it sparse on the first write, with no hashing |
| `data_seal` | hashes the finished partial file, refuses it when the digest does not match, and commits it as `data_put` does |

`data_put_at` is safe to send from several connections at once because each piece names where it goes and no two ranges overlap. The hash moves to `data_seal` because a hash over a stream cannot be computed out of order, and it is computed by the worker reading its own file, which also checks that every range arrived.

The ranges are contiguous and equal but for the last, so a sender reads one slice of the local file and nothing is buffered whole. A stream that fails fails the placement: the partial file is removed by the next `data_put_at` at offset zero, and nothing is committed without a matching digest.

The single stream path is unchanged for a blob under the threshold and for an account that sets one stream, because opening four connections to send 8 MiB costs more than it saves.

#### Where the bytes come from <!-- id: project-data-transfer -->

The runtime keeps a file blob cache at `<workspace root>/data/blobs/<first two hex characters>/<digest>`. A cache file is made read-only when it is committed. Before a call the local process asks the worker which digests that cache holds with the expected size, with one `data_have` request. Then:

| Provider | Missing blobs come from |
|---|---|
| persistent (`shell` or `tunnel` with `persistent = true`, `modal`, `elice` with a persistent account, `local`) | the local process over the channel. The cache is on the machine's own disk, so a later session already holds what an earlier one received |
| ephemeral, account sets `bucket` | the bucket. The local process lists the bucket once, uploads the digests the bucket lacks straight to it, and the worker downloads the rest into its cache |
| ephemeral, no `bucket` | the local process over the channel, every session |

`bucket = "<name>"` on an account names a Cloud Storage bucket for its data, reached as the `gcs` backend describes. `bucket_prefix` sets the object prefix, `letify` by default, and `bucket_endpoint` and `sts_endpoint` point the client and the token exchange elsewhere. A persistent account ignores `bucket`.

Google Drive is a store, not a volume: it does not attach to a runtime as a disk, it belongs to no provider, and every provider that can reach `googleapis.com` over HTTPS reaches the same one. It is declared once per machine with two top-level settings in `~/.letify/config.toml`: `drive_login = "<alias>"` names the account whose Google login letify uses, and `drive_project = "<project id>"` names the Google Cloud project the Drive API bills its quota to, which has to have the Drive API enabled. Both are needed; either alone is refused naming the other. `drive_endpoint` points the client and the runtime at another Drive API host, for a test. The named account's stored token has to carry the `drive.file` scope, which the Colab login already does, so no new login is asked for. `drive.file` lets letify read and write only the files it created, and never the rest of the person's Drive.

Drive is fast for a few large files and slow for many small ones, which decides what letify puts there. From a Colab runtime and a Kaggle runtime, one 1 GiB file uploaded at 38.1 and 71.6 MiB/s and downloaded at 176.6 and 182.9 MiB/s, and fifty 1 MiB files took 109.3 s and 87.4 s, about two seconds each, because every Drive file is an API call of its own. So letify puts environment archives there, one file per environment, and never project data, which is often many small files and stays on the channel or the bucket.

Letify keeps its files in a folder named `letify` at the root of that Drive, one file per blob named by its digest, and each ref as a small file named `ref <name>` holding the digest. The runtime moves an archive itself in both directions, so it never crosses the client's link: after a sync the worker uploads the packed archive with a resumable upload, and a later session's worker downloads it. For a download the client mints a short-lived access token from the stored refresh token and sends it with the request; the worker uses it for that request only and does not write it to disk. For an upload the client creates the resumable session itself and sends the worker only the session URL, which authorizes that upload alone, so the worker never holds a token for it. A Drive request that fails is not retried into a slower path: a failed restore makes the session sync and say `letify: <runtime>: not using the Drive store (<reason>); syncing`, and a failed pack, which comes after the sync, leaves nothing cached and says `letify: <runtime>: not using the Drive store (<reason>); not caching the environment`.

An ephemeral provider uses the Drive store for its environment archive when the machine declares one and the account sets no `bucket`, which keeps precedence. A provider whose environment survives the session on its own disk or volume does not use it. An archive on Drive is an uncompressed tar, because compression was most of the cost: on a Kaggle runtime, packing a 5.5 GB environment as tar.gz and uploading it took about 12 minutes, against an upload of roughly 77 s for the uncompressed tree at the measured rate.

Whether an archive is worth it is measured, not assumed, because a provider with a fast package index can build faster than it restores. On a Kaggle runtime the same 5.5 GB environment built in 35.4 s and restored from Drive in about 90 s. So after a sync letify packs only when the build took at least twice as long as the archive would take to restore, estimated as the project directory's size over 176 MiB/s, the slower Drive download measured, plus the same size over 170 MB/s, the extraction rate measured on a sandbox disk. The record beside the archive keeps the build seconds and, once a session has restored from it, the restore seconds that session measured; a later session restores only while the measured restore is shorter than the measured build, and syncs otherwise, saying `letify: <runtime>: syncing rather than restoring from Drive, because a restore took <s> s against a <s> s build`. The factor of two is there because packing has a cost of its own that the comparison leaves out: on a Kaggle runtime a 7.2 GB environment that built in 87.6 s against an estimated 81 s restore was packed, which would save about 6 s a session at the price of the pack.

The pack to Drive runs on the worker beside the session's calls, not before them. After the interpreter check the session starts the pack as a background job and returns, so the first call starts at once; the worker answers calls on its main thread while a separate thread writes the tar and uploads it, and the archive's ref and build record are written only when the upload completes. The upload session needs the archive's digest and size, so the worker reports them once the tar is written, and a client thread that checks every 2 s creates the resumable session and hands its URL to the worker, which then uploads; the client records and reports the result at the start and end of a call and at session close. A session that ends first leaves no ref, and the next session syncs and may pack again. While it runs the pack says nothing more after `caching the environment, <size> GB`; when it ends it says `letify: <runtime>: cached the environment, <size> GB in <s> s (<rate> MiB/s)`, or the Drive failure line above, on standard error of whichever call or session close observes it first. The pack tolerates a tree that changes under it, because the first call runs beside it. A file or directory that disappears between the walk listing it and the tar reading it is left out of the archive, not an error. Temporary bytecode files named `<name>.pyc.<digits>`, which the interpreter writes and renames while a call imports a module, are left out. Other `__pycache__` content stays in the archive, so a restored environment does not recompile on import. The archive digest and size are computed over the bytes written, so they describe exactly the members it holds. Closing the session waits up to 60 s for a pack still running and then abandons it, saying `letify: <runtime>: not caching the environment, because the session closed <s> s into the pack`.

Drive's own limits apply. The archive counts against the Google account's storage, which is the person's own plan. Google documents a daily upload limit of 750 GB per user for Google Workspace accounts, independent of the storage plan; an environment archive is a few gigabytes, so letify does not approach it. Standard use of the Drive API costs nothing, and Google documents that exceeding its request quota is planned to be charged to the project's billing account later in 2026; letify's requests are a handful per session against a quota of 325,000 units per user per minute.

The file blob cache lives inside the runtime's container, so it disappears when the container does. A later container on the same ephemeral provider can therefore fetch from an object store outside the container or from the local process, and from nothing else, which is why `bucket` exists. The two problems are answered separately: the bucket removes the repeated upload of a dataset the account has already sent once, and the send order with the background sender removes the wait before the first step. Neither replaces the other.

Over the channel, a file travels in pieces of at most 8 MiB, each one a `data_put` request carrying the piece as an out-of-band `DATA` frame, its offset, and whether it is the file's last. Every piece of a call, across all of its files, is sent on one stream in send order, and the local process does not wait for a reply between two pieces: it keeps at most 8 pieces unanswered, which is 64 MiB in flight, as Waiting for a reply describes. So the link carries the next piece while the worker writes the one before, and a small file costs no round trip of its own. The worker appends each piece to `<digest>.partial.<pid>` in arrival order and answers it, and after the last piece of a file checks the digest of the whole file and renames it into the cache. A digest that does not match fails that piece's reply, which raises `RuntimeFailure` on the local side, and nothing is renamed. The local process reads every outstanding reply before it sends the call, so the first wave is placed when the body starts.

From the bucket, the worker receives one `data_pull` request naming each missing digest's object URL and the request headers, which carry a read token downscoped to the bucket and prefix exactly as Materializing into a runtime describes. It downloads up to 8 objects at a time into the cache with the same partial file and digest check, and discards the headers when the request finishes.

An upload of 64 MiB or more shows the download progress line of Installing external tools on standard error, with `uploading` in place of `downloading`.

#### The send order and the first wave <!-- id: project-data-send-order -->

The local process does not send the whole dataset before the call. It computes a send order over the missing blobs, sends the first wave of that order, sends the call as soon as that wave is placed on the runtime, and keeps a background sender pushing the rest in the same order while the call runs. So the wait before the call is the first wave, not the dataset.

The first wave is decided before the call is sent, by analysing what the local process already holds, because nothing is running remotely yet and there is nothing to observe. The order after the call starts comes from the runtime instead, from the reads the body actually makes, which Observing the read order on the runtime describes. The code-object scan below serves the first wave only and is not the source of the later order.

The analysis reads three things, in this order of authority:

1. **The pickled arguments.** An object among the arguments, defaults, closure cells or referenced globals that carries a file order gives that order directly. A list, tuple or dict of detected paths is read in its own order. An object that exposes `letify_read_order()` returning an iterable of `os.PathLike` is asked, and its answer is used as given. A `torch.utils.data.Dataset` is inspected for a sequence attribute of detected paths, `samples`, `imgs`, `files`, `paths` or `image_paths`, the names PyTorch's own dataset classes use. When a `torch.utils.data.DataLoader` is among them, its `sampler` or `batch_sampler` is iterated once with the generator it carries, and the indices it yields reorder that sequence. So a shuffled loader with a fixed seed gives the exact epoch order, and an unseeded one falls to the sequence's own order.
2. **The function's code.** The declared function's code object, and the code objects of the functions it names in its globals to a depth of 2, are walked for the constants and names they carry. A detected path that appears as a constant, or a global whose value is a detected path, is ordered by the position of its first read. A read is a call in the code to `open`, `io.open`, `os.open`, `Path.open`, `read_text`, `read_bytes`, `np.load`, `np.memmap`, `torch.load`, `pandas.read_csv`, `pandas.read_parquet`, `PIL.Image.open`, `json.load`, `pickle.load` or `safetensors.torch.load_file`, taken by attribute or function name, with the path as an argument. A detected directory named by a call to `glob`, `rglob`, `iterdir`, `listdir`, `scandir` or `walk` contributes all of its files at that position, in manifest order.
3. **The manifest.** Everything the first two steps did not place, and every detected path when they placed nothing, follows in manifest order, that is by detected path index and then by relative POSIX path.

The analysis reads objects and code. It imports nothing, calls no user function except a sampler's iteration, and catches every exception it raises: an analysis that fails falls back to manifest order for the paths it could not place, and the call is not affected.

The first wave is the leading part of the send order, cut at the first of 512 MiB and 256 files. An account sets both with `data_first_wave_mib` and `data_first_wave_files`, and `data_first_wave_mib = 0` sends the call with nothing placed. A blob the runtime or the bucket already holds costs nothing and does not count against either limit.

A declaration overrides the analysis. `@let.function(data_order=...)` takes an iterable of `os.PathLike`, or a callable taking the call's bound arguments and returning one, and its answer is the send order, with anything it leaves out following in manifest order. `data_first_wave=<n>` on the same decorator counts the leading entries of that order to place before the call, in place of the byte and file limits. An explicit `data_order` also outranks the runtime's observation, so a user who knows the order is never second-guessed.

#### Observing the read order on the runtime <!-- id: project-data-observed-order -->

Once the call is running, the order comes from the reads the body makes, not from a prediction. The worker instruments three points, each of which calls the original unchanged and only reports what it saw to the worker's send order queue, which reorders the local process's background sender through `data_want` requests naming a list of digests in the order they are wanted.

1. **`torch.utils.data.DataLoader`.** The worker wraps the class in the process that runs the body. On iteration it reads the loader's `sampler` or `batch_sampler` ahead of the loop, `data_prefetch_batches` batches in advance, 64 by default on the account, maps each index to the dataset's file through the sequence attributes The send order and the first wave lists, and reports those digests. This is the main source: a shuffled sampler with a fixed seed yields its indices long before the loop reaches them, so the request goes out many batches ahead of the read. The worker never imports PyTorch to set this up. It wraps the class the moment the body imports `torch.utils.data`, or at once when the module is already imported, so a call whose body never touches PyTorch pays nothing and its files stream without the wrapper's import on the call's path.
2. **`Dataset.__getitem__`.** Wrapped as the fallback for a body that indexes a dataset without a `DataLoader`. It reports the files that item names, and the next `data_prefetch_batches` indices in the dataset's own order.
3. **`builtins.open` and `pathlib.Path.open`.** The same wrapper the body sees for a file that has not arrived reports every opened path under a call directory, arrived or not. This is one step behind the read it reports, so it is a hint for a sequential pass over a directory, not a prefetch.

A `DataLoader` with `num_workers > 0` reports through the parent. The wrapper reads the sampler in the parent process, where the indices are produced, so a worker process sends nothing and needs no channel of its own. A worker that reaches a file the parent did not report falls back to the blocking read of Streaming the rest while the call runs.

`data_observe = false` on the account turns all three wrappers off, and the send order stays as the first wave analysis left it. Nothing else changes: the blocking read still serves a file that has not arrived.

A missed prediction is logged. When the observed order asks for a digest the send order had placed later than the next 32 entries, the worker counts it as a miss, and the call's data log line reports the misses through `first access waited`, with the blocking reads reported separately by the line Streaming the rest while the call runs names.

#### Streaming the rest while the call runs <!-- id: project-data-streaming -->

Everything streams. There is no dataset size below which the old behaviour of sending every blob before the call is kept, because two paths would be two behaviours to specify, to test and to explain, and the streaming path already sends a small dataset in its first wave: 512 MiB at the measured 85 to 90 MiB/s is the same 6 seconds either way.

The call request carries the manifest: every file of the call keyed by the runtime path it is placed at, with its digest and size, and the send order the local process derived. The worker keeps both for the life of the call. It travels inside the call request rather than as a request of its own, because a separate message could arrive after the call it describes and the worker would then answer a read with no manifest to answer it from. It is what makes a directory listing complete before any byte of it has arrived, which What the body sees before a file arrives describes.

The background sender then sends the blobs that are not yet placed, in send order, as the pipelined `data_put` pieces Where the bytes come from describes, on the same stream the first wave used. It runs on the session's channel beside the call, and a blob is never sent twice. A digest the worker asks for with `data_want` goes out after the pieces already in flight, at most 64 MiB, and before any file the sender has not started, so a blocking read is answered ahead of the rest of the queue but never interrupts a file in the middle.

A call whose files the runtime already holds streams nothing, and pays for none of this. The local process sends such a call with no manifest, no send order and no observation settings, and asks for no wait statistics when it ends. The worker then places every file before the body starts, writes no manifest file for a spawned child and wraps no data loader, because each of them could only answer that every file is already there. The patch stays installed, because Copy on write answers from it for the links the call placed, and it costs one path check per open. This is the repeat run of a dataset a researcher is iterating on, so it is the common case rather than an edge one, and the streaming machinery must not tax it. The data log line still reports what was detected and what was already on the runtime.

For an ephemeral provider with a `bucket`, the same order governs both halves: the local process uploads the missing blobs to the bucket in send order, and the worker pulls in send order with up to 8 objects at a time, so the runtime pulls directly and the local uplink is out of the path for every blob the bucket already holds. The worker is told a digest is available to pull by a `data_pull` request the local process sends as each upload completes.

A blocking read is the backstop, not the mechanism. When the body opens a file whose blob has not arrived, the worker sends one `data_want` request naming the digest, the sender moves that digest to the front of its queue, and only the thread that opened the file waits. The call, its other readers and the background sender keep running. Every `data_want` means the analysis predicted the order wrong, so the worker counts them and the data log line reports the count and the total wait, and a call with at least one blocking read prints on standard error:

`letify: data waited for <files> files <size> not sent in time, <seconds> s total, first <relative path>`

#### What the body sees before a file arrives <!-- id: project-data-pending -->

The layout is complete before the call starts and only file contents arrive later. The worker creates every directory of the manifest in the call directory, and places a file at its runtime path only when its blob is complete in the cache, by the hard link or copy of Materializing and the rewritten path. Nothing is placed half written, so a file that exists on the runtime's real file system holds all of its bytes. A path that already holds a different file is replaced rather than unlinked and relinked: the hard link is made at a `.letify-placing.<pid>` name beside it and renamed over the path with `os.replace`. Unlinking first leaves the final name absent for as long as the link takes, and a body that listed the directory and then stats the name it was given fails with `FileNotFoundError` in that window, which is the one thing this section promises cannot happen. Two threads may place the same path at once, because the sweep that opens the call and the data thread both place, so each names its own staging file by process and thread and a placement that cannot stat the path afterwards leaves it pending and reports nothing placed rather than raising. The other thread finishes it. Raising there ends the whole call, which is how this race surfaced: `FileNotFoundError` on a file the body had just listed.

A file that has not arrived is answered from the manifest instead. The worker installs a patch in the process that runs the body, covering paths under the call directory only:

| Call | Before the file arrives | After |
|---|---|---|
| `os.listdir`, `os.scandir` | every manifest entry of that directory, arrived or not, so `Path.iterdir` and `glob` are complete from the start | the same entries |
| `os.stat`, `os.lstat` | the manifest's size and mode, so `Path.exists()` is `True`, `Path.is_file()` is `True` and `Path.stat().st_size` is the final size | the real file's `stat` |
| `builtins.open`, `io.open`, `os.open` | sends `data_want` and blocks that caller until the blob is placed, then opens the real file | opens the real file, after the conversion of Copy on write when the mode writes |

A data loader therefore lists the directory, gets every file, and reads them in an order the send order was built to match.

The patch lives in the worker process, so a body that forks, including a PyTorch data loader worker, inherits it. For a process started fresh, such as one spawned by `multiprocessing` with the `spawn` method, the worker puts a directory holding a `sitecustomize.py` on `PYTHONPATH`, which installs the same patch at interpreter start. It is `sitecustomize` and not a `.pth` file: `site.py` executes a `.pth` only in a directory it adds through `addsitedir`, and a `PYTHONPATH` entry is put on `sys.path` without that, so a `.pth` there is never run. `sitecustomize` is imported by `site.py` from anywhere on the path, which is why it works. A directory letify adds goes first, and the module imports any `sitecustomize` already importable after it, so one the user installed still runs. That patch saves the real `os.stat` before replacing it and asks every question about a file through the saved one, because `os.path.exists` goes through `os.stat` and `os.stat` is what the patch replaced: asking it from inside the patch calls the patch again and recurses until the interpreter stops. A spawned child hit exactly that.

That patch also converts a link before a write, as [Copy on write](#project-data-cow) describes for the worker, because a placed file is a hard link to the cache blob and a write through it writes into the cache. It cannot read the worker's placed map, so it converts any path under the call directory whose link count is above one, which is what a hard link into the cache is. Without this a process the body starts fresh writes through the link, the blob stops being the file it is the digest of, and `_data_check_cache` removes it at the call's end: a later call that deduplicates an identical output to that digest then fails to stream it, and a call that deduplicated to it before the removal was handed the wrong bytes. A live session hit the first of those, writing checkpoints from two child processes into a declared output tree. A process the body starts that is not a Python interpreter, for example an `ffmpeg` invocation, sees only the files that have arrived, and the declaration should name `data_first_wave` large enough to cover what it reads.

The worker writes that manifest, installs the patch and wraps the loader while holding the same lock the data thread takes to place a file. The data thread moves a path out of the pending map and into the placed map as each blob completes, so a writer reading the live maps could see a path in neither of them, or fail outright because a map changed size while it was being read.

The body thread reads the pending map only through a snapshot it takes under that same lock, and iterates the snapshot rather than the live map. A directory listing therefore never observes a map that the data thread is changing size, so `os.listdir` and `os.scandir` cannot fail mid listing.

A listing takes the pending snapshot first and reads the real directory second. The data thread places a file before it removes the path from the pending map, both under the lock, so a file placed between the two steps is in the snapshot if it was still pending, and on disk if it was not. A listing is therefore complete at every moment of the call, not only once streaming settles.

A `stat` cannot take that snapshot first, because it is on a data loader's hot path and every call would pay for it. It reads the real file first instead, and when that finds nothing and the manifest has no pending entry either, it looks at the real file once more rather than reporting the file missing. Those two answers together mean the data thread placed the file and cleared its pending entry between the two reads, so the second look finds it; a path that is genuinely absent raises on the second look as it should. Without it a body that listed the directory and then stats a name in it fails with `FileNotFoundError` on a file that is on disk by the time the error is raised.

#### When a blob does not arrive <!-- id: project-data-streaming-failures -->

- **A blob that never arrives.** A `data_want` whose blob has not grown for `data_wait_timeout` seconds on the account, 600 by default, fails that open with `RuntimeFailure` naming the relative path, the digest, and how much of the blob had arrived. The call is not killed, because the body may handle it; the failure is infrastructure, so a retry of the call is allowed. The timeout counts time without progress rather than total time, because a blob large enough to need longer than the timeout at the link's rate would otherwise fail however healthy the transfer was: 11.3 GB needs 19.3 MiB/s to land inside 600 s, and a Modal path measured at 45.3 MiB/s for one blob alone did not reach that behind 37 other files. The worker reads the size of the partial it is writing, so progress is the bytes on its own disk and not an estimate.
- **A sender that stops.** The background sender raising leaves every blob still queued unsendable. letify says so once, `letify: data sending stopped after <n> of <n> files, <n> not sent: <error>`, and tells the runtime, which wakes every reader waiting on one of those blobs with `RuntimeFailure` naming the file and that reason, and fails a reader that arrives later at once. Waiting it out instead costs `data_wait_timeout` once for every blob still queued, which is how a hundred queued shards become an hour of silence.
- **A client that disconnects mid stream.** The session ends as any lost channel ends it. Every blocked reader is woken with `RuntimeFailure`, the call ends with it, and no partial file is ever placed or read. A `.partial` file is removed when the worker next starts.
- **A call that finishes before the background transfer.** The transfer is cancelled, both the channel sender and any bucket upload not yet started. A blob already committed to the cache stays and counts as held for the next call, and a partial one is removed. The write-back and the `data_evict` request follow the cancellation, in that order.
- **A bucket-backed ephemeral provider.** A pull that fails is retried twice with the same downscoped headers, then a third time with headers the local process derives again, and a pull that still fails fails the open with `RuntimeFailure`. A `data_want` for a digest not yet uploaded moves that object to the front of the upload queue, and the worker pulls it when the local process sends its `data_pull`.

#### Ordering with write-back and the cache budget <!-- id: project-data-streaming-order -->

**A write-back that fails leaves no empty directory behind.** A file is written to a
`.<name>.letify-partial.<pid>.<thread>` beside its target and renamed over it, so a reader never
sees a half written file, and the target's parent directories are created immediately before that
rather than as a tree up front. A stream that fails after those directories were created would
leave them empty, and a resume that picks the newest directory by name then trusts a checkpoint
that holds nothing: a live session lost about 2,300 steps that way, on four directories whose
files never arrived because the blobs they streamed from had been pruned. So the write-back
removes the directories it created itself, innermost first, when its file does not arrive, and
only while they are still empty. A directory that already existed, or that holds anything, is left
alone.

This covers a write-back that fails, not a client that is killed. A process that dies between the
`mkdir` and the rename cannot clean up after itself, so a resume that reads a directory name still
has to check for the file it needs.

**A blob is dropped on its content, not its timestamp.** A size that differs from what placement recorded is conclusive, so the blob goes. A size that matches while the mtime differs is not: the content may be identical and only the timestamp new, which is what a file copied back with the same bytes looks like. The worker hashes it and keeps it when the digest still holds. Dropping on the timestamp alone loses a blob every other placed path with that digest still needs, and a session that restored its blobs by copying them back had each copy dropped again on its new mtime, which is how a loop meant to repair the store kept emptying it.

Hashing costs the read, which is why it is only done for the ambiguous case; a size change needs no hash.

**A blob the cache drops is reported.** Removing a file a call may still need is worth a line, so
the worker prints one on standard error when it drops a blob because the file it is the digest of
was written through its hard link: `letify: data cache dropped <digest>, written through its link
(<size> bytes at <mtime>, placed as <size> at <mtime>)`. The client writes it live as it writes any
other worker output. Without it a blob could vanish and leave only the failure of whatever asked
for it next, which cost a live session two days of guessing between this and the budget.

A blob still being written is never evicted. Runtime data cache budget skips a blob whose link count is above 1 and one used within the past 600 seconds; a blob that is pending or in flight for any running call is skipped as well, by the manifests the worker holds, and partial files are skipped as they already are.

A write-back waits for nothing that is still arriving. It runs after the transfer is cancelled, and it uses the worker's manifest to decide what to walk: a file that was never placed is unchanged by definition, so it is not fetched, not hashed and not written back. A file placed during the call is compared exactly as Writing back describes.

#### Materializing and the rewritten path <!-- id: project-data-materialize -->

Each call that carries data gets a call directory, `<workspace root>/data/calls/<call id>`, where the call id is 16 random hex characters. The `n`th distinct detected path, counted from 0, is placed at `<call directory>/<n>/<name>`, where `<name>` is the local path's final component. A file is placed there; a directory is recreated there with every manifest entry at its relative path. For a path that does not exist, only `<call directory>/<n>` is created, so the body may create a file or a directory at the runtime path. Every entry, an input-only file and a file inside a directory alike, is a hard link to the cache file, or a copy where a hard link fails. A link costs one directory entry where a copy costs the file's bytes: placing a warm 10 GiB directory of 2560 files as copies cost 14 s of every call on dept_gpu and 6 s on the Local provider, and placing it as links costs under 0.1 s, measured in the copy on write experiment pull request. The body may still rewrite a file inside a directory, because the link becomes a private copy the moment the body opens it for writing, which Copy on write describes. The same local path detected twice in one call maps to the same runtime path.

In the pickled call a detected `pathlib.Path` is replaced by `pathlib.Path(<runtime path>)`, and any other `os.PathLike` by the same `pathlib.Path`. The worker creates the call directory before it loads the call, and removes it after the call's outcome is computed, whether the body returned or raised.

#### Copy on write <!-- id: project-data-copy-on-write -->

A placed link becomes a private copy when the body opens it for writing, so no write of the body reaches the cache file and the copy is what Writing back sees.

The worker installs the patch of What the body sees before a file arrives for every call that placed at least one link, not only for a call with files still arriving. When the body calls `builtins.open` or `io.open` with a mode containing `w`, `a`, `x` or `+`, or `os.open` with `O_WRONLY`, `O_RDWR`, `O_APPEND` or `O_TRUNC`, on a path the call placed as a link, the worker copies the cache file to `<name>.letify-placing.<pid>` beside it, renames the copy over the link with `os.replace`, and only then opens the file. `pathlib.Path.open`, `write_bytes` and `write_text` call `io.open`, so they are covered. The copy has the process's default file mode rather than the cache file's read-only mode, so a body that is not root can write it. A file the body only reads stays a link. A path is converted once, so a second open for writing finds the copy, and when two threads open the same link for writing at once, one converts while the other waits for it. The cache file's link count drops by one at the conversion, so Runtime data cache budget treats it as any other unlinked blob from then on.

A converted file is hashed after the call whatever its inode, size and modification time say, because the file system's timestamp granularity can be coarser than the time between the copy and the body's first write, and a write of the same size inside that window would otherwise pass for unchanged.

The patch covers the process that runs the body and everything it forks. A process the body starts fresh, a spawned interpreter or a program such as `sh` or `ffmpeg`, sees the link itself. Its write is refused by the cache file's read-only mode when the process is not root. When the process can write despite the mode, the bytes land in the cache file: the write-back copies the changed file out of the link first, so the local path receives the change, and the check after the call of Writing back then removes that cache file, so the next call sends the digest again. This is the accepted gap. The alternative, a writable copy of every file on every call, is what the 20 s paid for.

#### Data log line <!-- id: project-data-log -->

A call that detected data prints one line on standard error:

`letify: data <files> files <size> detected, <files> files <size> already on <the runtime|the bucket>, sent <files> files <size> before the call in <seconds> s, <files> files <size> during it in <seconds> s (<rate> MiB/s), first access waited <seconds> s`

The line is printed when the call has at least one input file, after the call's outcome is known, because what was sent during the call is not known before then. Sizes are in MiB with one decimal. `<the bucket>` is named when the bytes come from the bucket. `before the call` counts the first wave of The send order and the first wave, `during it` counts what the background sender delivered while the call ran, and the rate covers both. `first access waited` is the wall clock time in which at least one reader was blocked on a blob that had not arrived, and it is `0.0` when the send order was right.

The bytes of a blob still on the way are reported too, because the rate counts only blobs that
completed and a single large blob in flight therefore reads as `0.0 MiB/s` however fast it is moving.
A line whose dropped clause names files ends with how far they got,
`, 3 files 14985.8 MiB dropped when the call ended, 4512.0 MiB of them had arrived`, and the
background sender draws the same `uploading` progress line the first wave draws, which it did not
before: a blob sent beside the call reported nothing at all, so a transfer in progress and a transfer
that had never started looked the same. Both cost a reader an afternoon.

`already on` counts the blobs the runtime answered `data_have` with, not what is left after subtracting what was sent. The two differ whenever a blob was neither already there nor fully sent, and subtracting reports such a blob as having been there all along, which is the opposite of what happened. A blob the background sender was still carrying when the call returned is one of those, so the line ends with `, <files> files <size> dropped when the call ended` whenever there is one, and omits that clause when there is none. A dropped blob is not a failure: the call is over and its bytes are no longer needed, which is why the sender is cancelled. It is reported because a line that accounts for every detected file except the dropped ones cannot be read.

Cancelling the sender removes the partial file of a blob it was writing, in the runtime's blob cache as well as a parallel put's staged ranges. A full sized partial left behind counts against the cache budget and is never completed, because the digest it would be sealed under is only written when every range has arrived.

A call with an output location that returned prints a second line after the write-back:

`letify: data wrote back <files> files <size> in <seconds> s (<rate> MiB/s), <files> files <size> during the call, <files> files <size> already on the client`

The first count and size are the total written back, the background write-back of Writing back and the final write-back combined, and the rate covers both. The rate divides those bytes by the seconds spent carrying them, the background write-back's time inside its transfers plus the final write-back's own, and not by how long the background write-back was alive: it polls for the whole call, so dividing by its lifetime turned 1212.4 MiB carried in 19.5 s, about 62 MiB/s, into a reported 2.4 MiB/s. `<seconds>` is the final write-back's own time, as before. `during the call` is the part of that total the background write-back already delivered while the body was still running, counted as the call ran rather than only once it returned, so a long call's log line still shows separately how much of the output had already made it back before the call ended. `already on the client` is unchanged: files the local digest cache already held, fetched by neither path.

#### Writing back <!-- id: project-data-write-back -->

A write-back waits for nothing that is still arriving at the output location it is sending. Two write-backs run for a call with an output location: a background one while the call runs, and a final one after the call returns. A call that raised still runs the final write-back, under [A failed call](#project-data-failed-write-back).

The background write-back streams a completed output file to the local path as soon as it is complete, without the caller declaring anything new. The local process sends one `data_output_poll` request every `0.5` s, naming the call id and the output paths, and the worker answers with the relative path, digest and size of each file it has found complete since the poll before.

A file is complete when both of these hold:

1. No process on the runtime holds it open. The worker reads `/proc`, comparing the device and inode of every open file descriptor of every process with the output file's own, rather than hooking the close itself. The open and close patch of Copy on write, which `_data_install_patch` installs, sees the body's `open` and `os.open` calls but does not record which descriptor belongs to which path, so a close carries no path to act on; and a program the body started, which that patch does not cover at all, would be missed. `/proc` covers both, and any descriptor counts, read or write, because the flags cost another file to read per descriptor. Where `/proc` is absent the check is skipped and rule 2 stands alone.
2. Its size and its modification time in nanoseconds are what the poll before saw. This catches a writer that closed the file between two polls and reopened it to append, which rule 1 alone would call complete in the gap.

Rule 1 is what makes the rule safe. A writer that pauses between two writes to a file it still holds open leaves the size and the time unchanged, so rule 2 on its own would call a half-written file complete and send it; with the descriptor still open, rule 1 refuses it. A file that is never found complete, because the body holds it open until the end or the call returns first, is not sent by the background path at all, and the final write-back below collects it as it always has.

The worker walks an output with `os.walk`, which works the same whether or not the output already holds files placed for the call, because the listing the data patch answers is an iterator like the one the standard library returns. A poll that raises ends the background write-back for the rest of the call, so a walk that fails on an output holding placed files delivers nothing until the call returns. A file the background write-back has delivered stays on the client when the client process is stopped by SIGTERM or SIGINT before the call returns, because each file is renamed into place complete and nothing removes it on the way out.

Each file found complete is hashed and placed into the file blob cache exactly as the final write-back places one, except that it is copied rather than renamed, because the body may still write the next version of it at the output path.

A path written more than once during a call, such as a checkpoint overwritten on every epoch, is one relative path with a new digest each time it is found complete. The background write-back answers this by keeping the digest it last sent for that path: a poll that reports a different digest for a path already sent starts a fresh transfer for the new digest, and does not wait for or cancel one already in flight for an older digest. The two transfers are not ordered against each other: neither waits for the other, and neither is cancelled when a newer one starts. The local file after both finish is whichever one's `os.replace` ran last, and because `os.replace` is atomic, a reader never sees a half-written file either way. This matches the rule Writing back already states for two calls writing back to the same local path: the last transfer to finish wins, and no transfer is required to finish before a newer one for the same path is allowed to start.

The final write-back, after the body returns, is unchanged in what it detects: the worker walks each output's runtime path, as it always has, and renames every changed file into the file blob cache as before. What changed is that it is now incremental. Before fetching a listed file, the local process checks it against what the background write-back already sent for that relative path during the call: a file whose listed digest equals the digest the background path already delivered is skipped outright, counted as already sent rather than fetched again, because fetching it a second time would be a duplicate transfer of bytes the local disk already has. Only a file the background path never sent, or sent an older digest for, travels on the final write-back's own `data_stream` requests.

The final write-back starts only once the background write-back has stopped, including a file it was in the middle of carrying when the call returned, because the two decide from the same record of what was sent. The background write-back checks for the stop between files, so waiting for it costs at most the rest of one file. Starting early let the final write-back find a 402.2 MiB file already complete on the local disk while the background path had not yet recorded sending it, so the line counted it both as delivered during the call and as already on the client, and the final write-back then waited on the same output lock for the background transfer to finish, which is why that call reported 209.1 s.

The progress line counts only the bytes this write-back fetches. A file skipped because the background path or the local digest cache already has it is left out of the line's total rather than added to its progress in an instant, which drew rates such as 31830.2 MiB/s.

On the runtime, after the body returned and before the call directory is removed, the worker walks each output's runtime path as Which paths are data walks a directory, without following symbolic links. A file is unchanged when it is the hard link or copy the worker placed and its inode, size and modification time in nanoseconds equal those recorded when it was placed; it is not read. Any other regular file, a file Copy on write converted included, is hashed with the file digest, and a file whose digest equals the digest placed at that relative path is unchanged too. Each changed file is renamed into the file blob cache and made read-only, or dropped when the cache already holds its digest with its size. The worker keeps the list of relative path, digest and size per output under the call id until the local process asks for it with one `data_written` request, which removes it. The background poll above and the final `data_written` request keep separate bookkeeping on the worker, so one does not consume what the other needs.

When the runtime path of an output that did not exist is a regular file, the local path receives that file. When it is a directory, the local path becomes a directory holding the changed files. When nothing was created there, nothing is written.

Deletions are not written back. A file the body removed from an output location stays on the local disk, because a missing file on the runtime cannot be told apart from a file the body never needed, and write-back never destroys local data.

On the local side, a listed file whose local copy exists with the same digest, by the digest cache, is skipped and counted as already on the client. Every other file travels as one `data_stream` request naming its digest, not one request per piece, because a request per piece leaves the link idle for a round trip and for the runtime's own disk read between pieces.

The worker answers a `data_stream` request with a sequence of replies on that request's stream, each carrying at most 8 MiB of the file in order as an out-of-band `DATA` frame, the last one marked as the end. It reads and sends the next piece without waiting for the local process, so the pipe's own capacity is the only thing that paces it. A piece the worker cannot read ends the sequence with a failed reply, which raises `RuntimeFailure`.

The local process hands each piece to one writing thread through a queue holding at most 4 pieces, so receiving the next piece overlaps writing and hashing the one before it. The writing thread appends each piece to `.<name>.letify-partial.<pid>.<thread id>` beside the target and updates the file digest as it writes, rather than reading the file again afterwards. When the last piece has been written the local process compares the digest, then renames the file over the target with `os.replace` and records the new file in the digest cache. A digest that does not match raises `RuntimeFailure` and the partial file is removed. A download of 64 MiB or more shows the download progress line of Installing external tools.

Concurrent calls that write back to the same local path take one local lock per resolved local path, held for the whole write-back of that output. So one call's files land after the other's, never interleaved inside one file, and the last call to return wins per file. Files only one of the calls wrote are all kept.

A file placed as a hard link shares its inode with the cache file. When a process writes into such a file in place, which Copy on write leaves possible for a process the body starts fresh and running as root, the cache file no longer matches its digest. After every call, whether it returned or raised, the worker compares each placed cache file's size and modification time with those recorded at placement and removes the cache file when they differ, so the next call receives the digest again.


#### A failed call <!-- id: project-data-failed-write-back -->

A call whose body raised still writes back every output file that is complete, because the owner's real project paths must hold what the body wrote, as they do after a local run.

1. **What counts as failed.** Any exception that leaves the body on the runtime: an error the body raised, a `KeyboardInterrupt` delivered by [Ctrl-C in the owning process](#ctrl-c-in-the-owning-process) or `letify interrupt`. The same rules as a returned call apply, with one change: a file is written back only when no process on the runtime holds it open, by the `/proc` check of the background write-back. A file still open is skipped, because its bytes are not final. Where `/proc` is absent, no file is skipped.
2. **Order.** The worker unregisters the data patch, collects the complete files into the file blob cache as for a returned call, keeps the list for `data_written`, and then lets the body's exception propagate as the call's error. The owner runs its final write-back before it raises that error. User code errors are never retried, as before.
3. **No masking.** A failure inside the write-back of a failed call is printed to standard error as `letify: the write-back of the failed call did not finish: <error>`, and the body's exception is the one that propagates.
4. **Message.** The worker prints one line to standard error, once per failed call with an output location: `letify: the call failed; wrote back N file(s) (X MiB) that were complete, skipped M still open`. `N` and `X` count the files collected for the owner, `M` the files skipped because a process held them open.
5. **The call directory is kept.** The worker does not remove the call directory of a failed call when the body raised, so [Taking over a running call](#run-takeover) and [Reattaching after a lost channel](#run-reattach) can still collect the outputs. It writes the file `.letify-kept` in the directory and removes the directory when `data_written` has answered, when the worker ends at the lease deadline or is stopped, or when a later call in the same workspace finds it older than 3600 s (`KEPT_CALL_S`), which is how a directory left by a crashed worker goes. A takeover or a reattach finishes the write-back for its new owner with the record's `call_dir`, `blobs` and `outputs`, also when the call failed.
6. **Not covered.** A worker that is ended by `SIGTERM`, a shutdown frame or the lease deadline while the body runs runs the exit hooks and ends, and writes nothing back, because no owner is left to receive it. `SIGKILL` and the out of memory killer end the worker the same way.

#### Runtime data cache budget <!-- id: project-data-cache-budget -->

The file blob cache under `<workspace root>/data/blobs` is kept under a byte budget by evicting the least recently used blobs no running call links to.

The budget is `data_cache_gib` on the account, in GiB, when it is set. Otherwise it is the smaller of 50 GiB and half of the cache's current size plus the free space of the file system holding it, measured by the worker when it checks.

A blob's last use is its modification time. Committing a blob sets it, and the worker sets it to the current time for every digest a `data_have` request finds and every blob a call links or copies.

After each call whose data sending uploaded or pulled at least one blob, or whose write-back listed at least one file, whether the call returned or raised, the local process sends one `data_evict` request after the write-back has finished, with the cache directory and `data_cache_gib` in bytes or none. When the cache total is over the budget, the worker removes blobs oldest last use first until the total is within it, skipping:

1. a blob whose link count is above 1, because a running call's directory links it;
2. a blob last used within the past 600 seconds, because a call may have been told the runtime holds it and not yet linked it;
3. a blob a running call's manifest lists as pending or in flight, because it is still arriving for that call;
4. partial files.

So the cache can stay over the budget while every remaining blob is linked or recent. When at least one blob was removed, the local process prints one line on standard error:

`letify: data cache evicted <files> files <size> in <seconds> s, <size> of <budget> in use`

Sizes are in MiB with one decimal and `<budget>` in GiB with one decimal.

#### The cache command <!-- id: project-data-cache-command -->

`letify cache` shows the client digest cache, every local tree letify owns with its file count and size, and each provider's runtime file blob cache. `letify cache clear <target>` (or `letify cache clean <target>`) empties what is safe to clean. Credentials and configuration are never cleaned.

`letify cache` first removes every digest cache entry whose file no longer exists, then prints the digest cache's entry count and how many were removed. It measures every local directory under `~/.letify`: `cache` (including digest cache, filesystem stores, and redirected CLI homes), `tools` (installed binaries), `tmp` (temporary session files), `ssh` (multiplexing control sockets), `runtime` (local provider workspace), and `accounts` (credentials, marked non-cleanable). For each provider in the configuration whose runtime disk persists between sessions and already has a session running, it asks the worker with one `data_cache` request and prints the alias, the blob count, the total size and the budget. It starts a session only where starting one bills nothing, which is a provider whose runtime is this machine: a command that shows what is there must not create what is billed, and a configuration naming several providers would bill for all of them at once to print a listing. A provider with no session running is listed with `no session running`, and a provider whose runtime disk does not persist with `not kept between sessions`. Clearing a named provider still starts a session, because there the user named the provider and asked for the work. `--json` prints the same records under `digests`, `local` and `providers`.

`letify cache clear <target>` (or `letify cache clean <target>`) clears caches:
1. When `<target>` is a provider alias, it sends `data_cache` with `clear` set to that runtime. The worker removes committed blobs whose link count is 1, and the command prints `<alias>: removed <files> files <size>`.
2. When `<target>` names a local cache target (`cache`, `tools`, `tmp`, `runtime`, or `all`), it clears the corresponding local directories under `~/.letify`. Targets `accounts` and `config.toml` are refused because credentials and configurations are never cleaned.

The digest cache also drops entries whose file no longer exists each time it is saved.


### Backends

| Backend | Used by | Note |
|---|---|---|
| `filesystem` | `Local`, `Shell`, `Elice` | A directory. The local machine can be the origin others pull from. On Elice it sits on the machine's own disk. |
| `gcs` | `Colab` | A Colab runtime is a Compute Engine virtual machine, so this is an internal transfer. Use a multi-region bucket, because runtime placement is not selectable. The client is the standard library HTTP client against the Cloud Storage JSON API. |
| `modal` | `Modal` | A Modal volume, mounted beside the container. Reached through the Modal adapter, never through a `modal` import in the letify process. |

The `modal` backend uses Modal volume version 2, and sends `version` 2 on every volume op. A version 1 volume accepts a file above Modal's 4 MiB large-file limit and then fails to read it back. `ModalBackend.delete` removes a blob, and a blob already absent is not an error.

The `modal` backend acts as one Modal account. A volume option `account` names its alias, and a volume on a `Modal` provider defaults it to that provider's alias. A volume on another provider that names the `modal` backend without `account` raises `ConfigError`, because there is no account to act as.

Every backend answers "which of these digests are missing" with one listing rather than one request per digest, because object level requests are billed and add latency.

### Google login for gcs <!-- id: gcs-login -->

> The `gcs` backend borrows the user's existing Google login. It stores no credential and adds no dependency.

The client calls the Cloud Storage JSON API at `https://storage.googleapis.com`: a listing with `prefix` and `pageToken` for `missing`, a media upload for `put` and `write_ref`, and a media download for `get` and `read_ref`. A volume option `endpoint` points it elsewhere. A request that answers 404 means the object is absent; any other status that is not 2xx raises `RuntimeFailure` naming the status and the object.

The access token is looked up in this order, the first that answers wins:

1. The `GOOGLE_OAUTH_ACCESS_TOKEN` environment variable, used as it is.
2. Application Default Credentials: the file named by `GOOGLE_APPLICATION_CREDENTIALS`, or `application_default_credentials.json` in the gcloud configuration directory (`~/.config/gcloud/` on Linux and macOS, `%APPDATA%\gcloud\` on Windows). A file of type `authorized_user`, which `gcloud auth application-default login` writes, is exchanged for an access token by posting its refresh token to its `token_uri`, `https://oauth2.googleapis.com/token` by default, with the standard library HTTP client.
3. `gcloud auth print-access-token`, when `gcloud` is on `PATH`.

A token is reused until 60 s before it expires. A service account key file is refused with its reason, because exchanging one needs an RSA signature the standard library cannot make; `gcloud auth activate-service-account` followed by rule 3 covers that case. When no rule answers, the backend raises `ProviderUnavailable` for `gcs` saying that no Google login was found and naming `gcloud auth application-default login` and `GOOGLE_OAUTH_ACCESS_TOKEN`.

### Named handoffs on the Drive store <!-- id: drive-handoff -->

> `letify.stash(name, path)` puts a file or directory on the machine's Drive store under a name, and `letify.unstash(name, path)` puts it back, in a later call on any provider or in the local process.

A handoff is what a volume cannot be: a value written on one provider and read on another, such as a checkpoint written on Kaggle and resumed on `dept_gpu`. A volume belongs to one provider and stays attached to it, so letify keeps the two apart. `stash` and `unstash` take no provider and no volume.

`stash(name, path)` packs `path`, a file or a directory, into an uncompressed tar whose members are relative to `path`'s parent, so the tar holds the one entry `path`'s base name. Its digest, letify's content hash as the blob store uses it, names the blob in the `letify` folder, and the ref `ref stash/<name>` holds that digest. It returns the digest once the upload has finished and the ref is written. Stashing a name again moves the ref, and the blob the ref named before is deleted unless another `stash/` ref still names it. Whether another ref names it is decided from one listing of the `letify` folder: a ref holds the digest text and nothing else, so its Drive `md5Checksum` names its content, and no ref is downloaded. An upload of the same digest that Drive already holds sends nothing. The tar keeps each member's modification time, so a file rewritten with the same bytes gives a new digest.

`unstash(name, path)` reads the ref, downloads the blob, checks its digest, and unpacks it so that the tar's one entry lands at `path`, replacing what `path` held. It returns `path` as a `pathlib.Path`. When no ref `stash/<name>` exists it returns `None` and changes nothing, so `if letify.unstash("ckpt", ckpt_dir) is None:` starts from scratch. A digest that does not match raises `RuntimeFailure` and leaves `path` untouched.

`unstash(name)` with no path returns the handoff in memory and writes nothing to disk: a `dict[str, bytes]` that maps the path of each regular file in the tar, as stored (`ckpt/model.safetensors` for a directory handoff, `checkpoint.safetensors` for a one-file handoff), to that file's bytes. Directories are not entries. It returns `None` when no ref `stash/<name>` exists. Every byte of the download is hashed as it is read, and the dict is returned only after the digest matches; a digest that does not match raises `RuntimeFailure` and returns no dict. Peak memory is about the handoff's size, not twice it, because the download is read sequentially and each member's bytes are read from the response with one `read(size)` call into the bytes object the caller receives: no chunk list is joined, no archive is held whole, and tar headers (GNU long name records and pax records) are parsed as they arrive. It works in both places below with the same result.

A name is 1 to 128 characters of letters, digits, `.`, `_` and `-`, and does not start with `.`; anything else raises `ValueError` naming the rule. Names are shared by every project on the machine's Drive store, so a project that wants its own space puts its name in the handoff name.

An upload to Drive resumes after a failed piece instead of starting again. When a piece of the resumable upload fails with a network error, a timeout, or HTTP 500, 502, 503 or 504, the sender asks the session where it stands with an empty `PUT` carrying `Content-Range: bytes */<size>`, Google's documented status query. A 308 answer with `Range: bytes=0-N` means the next byte to send is `N+1`, a 308 without `Range` means 0, and a 200 or 201 answer means the upload is complete and the body carries the file id. The sender seeks the file to that offset and continues, so bytes the session already acknowledged are not sent again. It waits 1, 2, 4, 8, 16 and 32 s before the successive attempts and gives up with `RuntimeFailure` on the seventh consecutive failure. Only failures with no progress between them count: a piece that is acknowledged, or a status query that shows a larger offset, resets the count, so a long upload that keeps progressing survives any number of scattered errors. A failed status query counts as a failure. HTTP 404 and 410 mean the session expired and raise `RuntimeFailure` saying so and that the upload must start again. Any other 4xx except 308 is not retried. Each resume prints `letify: Drive upload resumed at <offset> of <size> after <error>` on stderr. The function uses the standard library only, so the worker runs the same code as the client, and this applies to the archive upload of the Drive store and to `stash` alike.

The name `unstash` is not `fetch`, because `letify.fetch(tensor)` already reads a tensor back in `host=local`.

Both run in two places with the same result:

- **In the local process**, the client moves the bytes itself with the `DriveBackend` of Google Drive is a store, not a volume.
- **Inside a shipped function**, the worker moves the bytes between the runtime and Drive and they never cross the client's link. The worker asks the local process for a grant with a one-way request on a reserved stream, as `all_reduce` asks for a peer table, and the local process answers with the light op `drive_grant`: for `stash`, the existing digest or a resumable upload session URL for the archive's size, which the local process creates as Google Drive is a store, not a volume describes; for `unstash`, the blob's media URL with the short-lived request headers, or a reply that the name has no ref. After a `stash` upload the worker reports the Drive file id and the local process writes the ref and answers. The replaced blob is deleted after that, on a thread of the local process, so the answer never waits for the deletion and the worker's grant timeout counts only the ref write. A deletion that fails prints `letify: drive handoff <name>: the replaced blob <digest> was not deleted: <error>` on stderr and leaves the blob; the worker's `stash` has already returned. A request the worker cannot send prints `letify: drive request <kind> <name> was not sent: <error>` on the worker's stderr, so a grant timeout that follows names its cause. The worker holds no refresh token and writes no header to disk. The local process prints one line on stderr for every grant it answers, `letify: drive grant <kind> <name>: answered in <s> s`, and when sending the answer fails, `letify: drive grant <kind> <name>: the answer was not delivered after <s> s: <error>`. A worker that waits out its grant timeout can then be matched to the local side: either no request arrived, or the answer did not reach it. When the call ends while a grant is still being made, for example a slow Drive call, the watcher waits 30 s for it and then prints `letify: drive grant <kind> <name>: still running after <s> s when the call ended; its result will not be reported`, so the missing `answered in` line has a stated cause.

A body run on a one-shot channel, which has no stream back to the local process, cannot ask for a grant, so `stash` and `unstash` there raise `UnsupportedMode` naming the provider rather than reading the runtime's own configuration.

The worker sets the environment variable `LETIFY_WORKER_PID` to its process id, so a process the body starts, such as one per GPU, inherits it without the grant hook. `stash` and `unstash` called there raise `UnsupportedMode` naming the handoff, saying the call must be made from the process letify runs the body in and not from a child process it started, and neither reads the configuration nor touches Drive.

When the machine declares no Drive store, both raise `ConfigError` naming `drive_login` and `drive_project`. letify never falls back to another store or to the local disk. A Drive request that fails raises `RuntimeFailure` naming the Drive status and the name, and the function body decides whether to carry on.

## Environment

> An `Env` is a declaration keyed by the project's uv files, not a built image. Every remote runtime builds it with `uv sync` into a project `.venv` and runs the worker with that `.venv`'s Python.

`Env()` reads `uv.lock`. `pip_install`, `run`, `vars` and `ship` refine it and return a new value. The project directory is the directory holding the lock file. The key is a hash of the contents of `uv.lock`, `pyproject.toml` and `.python-version` in that directory, `Env.python`, and the refinements, so two declarations that agree share a pooled runtime and a cached archive.

A uv lock file resolves for every platform uv supports, so one lock file drives a Linux runtime from a Windows or macOS client. A `pip freeze` list does not, because it carries platform specific pins.

### Building the environment on a runtime <!-- id: remote-uv-sync -->

> The runtime receives `pyproject.toml`, `uv.lock` and `.python-version`, runs `uv sync --frozen --no-install-project` in a project directory, and starts the worker with that directory's `.venv/bin/python`. A default `Env()` does the same; no path installs into the system Python or installs nothing.

This applies to every provider except `local`: `shell`, `tunnel`, `colab`, `elice` and `modal`. A Modal sandbox image carries only what starts the bootstrap worker, so letify reaches the sandbox through the sync like every other package.

1. The local side reads `pyproject.toml` and `uv.lock` from the project directory, and `.python-version` when it exists. A missing `pyproject.toml` or `uv.lock` raises `ConfigError` naming the file and `uv lock`, before anything runs on the runtime. A lock that names neither `letify` nor `cloudpickle` raises `ConfigError` too, naming the lock and both packages: the worker unpickles the body with cloudpickle and a body that uses `session_cache` or any other letify name imports letify there, so such a lock fails on the runtime with `ModuleNotFoundError` after the session has already started. Refusing it locally costs nothing and says what to add. A lock written by hand for one small function is where this happens.
2. The worker writes them into the runtime's project directory, `<workspace root>/project/<env key>`. The workspace root is the provider's `workspace_root`, the one place every path letify writes on the runtime derives from, as Workspace root describes.
3. The worker runs `uv sync --frozen --no-install-project --python <major>.<minor>` in that directory, with the version `Env` records, as Interpreter version describes. uv creates `.venv` there, and downloads the interpreter when the runtime has none that matches.
4. Packages from `Env.pip_install` are installed with `uv pip install --python <project directory>/.venv/bin/python <packages>`. Commands from `Env.run` run through the shell with `<project directory>/.venv/bin` first on `PATH` and `VIRTUAL_ENV` set to the `.venv`. Variables from `Env.vars` are set in the worker's environment before the sync, so they reach every later step and user code.
5. The worker moves to `<project directory>/.venv/bin/python`, as Channels describes. On a one-shot channel every later program runs as `<project directory>/.venv/bin/python -c <program>`, a child of the provider's command, with its standard output passed through.

`--frozen` installs exactly what `uv.lock` says and never re-resolves, so the runtime holds the library versions the local `.venv` holds. `--no-install-project` is used because only the three metadata files travel: the project's own source is not on the runtime, so building the project there would fail. The project's own modules reach the runtime with the call instead, as Module shipping describes. letify itself is installed by the sync, because the project depends on it. A path dependency is installed from its locked path on the runtime, so one that exists only on the local disk fails the sync.

A failed sync raises `EnvironmentFailure` saying `uv sync failed on <runtime>`, with the command and the last lines of uv's standard error. `EnvironmentFailure` is a `RuntimeFailure`, so the call is retried on a fresh runtime.

The build says it is happening, because it is the longest step of a first session and its output is captured rather than streamed. One line goes to standard error before it starts and one after it ends, as connection decision lines do:

`letify: <runtime>: building the environment, <packages> packages from <lock>`

`letify: <runtime>: environment built in <seconds> s`

The package count is the number of `[[package]]` entries in the lock the local side already read, so it costs nothing to report and tells the reader whether to expect seconds or minutes. A 236 package lock carrying torch took 14 minutes on an Elice ondemand VM, which is normal for that lock and was indistinguishable from a hang. A session that restores an environment archive instead of syncing says so in place of the first line: `letify: <runtime>: restoring the environment, <size> from <store>`.

### Environment on the sandbox disk <!-- id: modal-env-disk -->

> On `modal` the project directory, its `.venv` and uv's cache live on the sandbox's own disk, not on the workspace volume, because importing a large package from a Modal volume reads thousands of small files over the network.

A provider's `env_root` names where the project directory lives instead of the workspace root. It is None for every kind except `modal`, whose `env_root` is `/root/.letify-env`. When `env_root` is set:

1. The project directory is `<env_root>/project/<env key>`.
2. The sync still points `UV_CACHE_DIR` at `<workspace root>/uv-cache`, as uv cache describes, because that rule applies regardless of `env_root`. uv falls back to a full copy instead of a hard link when the cache and the `.venv` are on different disks, which is the case here.
3. No environment archive is packed or restored, as on any persistent provider.

The sandbox disk is discarded with the sandbox, so every Modal session syncs from the package index. Everything else under the workspace root, volumes, argument blobs and temporary files, stays on the volume.

### Interpreter version <!-- id: interpreter-version -->

> The runtime's `.venv` always runs the same Python major.minor as the local process, and `Env` guarantees it.

`Env.python` records the major.minor of the interpreter in the process that declares the `Env`, `sys.version_info[:2]`, and the runtime always runs `uv sync` with `--python <Env.python>`, whether or not the project has a `.python-version`. Without this a wide `requires-python` such as `>=3.11` lets uv pick a different minor version remotely, and cloudpickle's bytecode for a `__main__` function fails on it.

Two declarations cannot diverge from the local process. Before any session starts, a `.python-version` whose major.minor differs from the local interpreter, or an `Env.python` that differs from it, raises `InterpreterMismatch` naming both versions. A `.python-version` naming a patch release, such as `3.12.3`, is compared by its major.minor.

### uv on the runtime <!-- id: uv-on-runtime -->

> The runtime uses the uv it has, and installs uv under the workspace root when it has none.

The worker looks for `uv` on `PATH`, then at `<workspace root>/uv-bin/uv`. When neither exists it downloads `https://astral.sh/uv/install.sh` over HTTPS with the bootstrap interpreter's `urllib`, sending `User-Agent: letify/<version>` as the section "User-Agent" requires, and runs it with `sh`, with `UV_INSTALL_DIR=<workspace root>/uv-bin` and `UV_NO_MODIFY_PATH=1`. That is the same as `curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="<workspace root>/uv-bin" UV_NO_MODIFY_PATH=1 sh`, and letify fetches the script itself so it does not need `curl` to reach astral.sh. The installer script does need one, though: it downloads the uv binary with `curl` or `wget`. So before running it, the worker checks that one of the two is on `PATH`, and when neither is it raises `uv cannot be installed on <runtime>: its installer needs curl or wget on PATH, and neither is present` rather than letting the installer fail with an unclear message. It writes only under the workspace root, so it needs no root and nothing outside the one directory an account may be restricted to. A failed download or a non-zero exit raises `EnvironmentFailure` saying `uv could not be installed on <runtime>` with the reason.

### uv cache <!-- id: uv-cache -->

> uv's package cache and tool installs sit under the workspace root. Managed Pythons use `<workspace root>/uv-python` by default, or the project tree when an ephemeral environment is archived.

uv installs a package into a `.venv` by hard linking it from its cache, and falls back to a full copy when the cache is on another filesystem. A container's home directory is often an overlay while the workspace root is a mounted disk, so the default cache under `~/.cache/uv` makes every new env key copy the whole environment on a persistent provider. uv's defaults for its managed Python interpreters, `~/.local/share/uv/python`, and for `uv tool run`, `~/.local/share/uv/tools`, sit under the home directory the same way, and some accounts can write nothing there at all: a workspace root such as `/workspace` on a department GPU server is the one path they may write to, so letify's own uv calls have to stay inside it whether or not the machine survives the session.

For an ephemeral provider that archives its environment, the default managed Python installation directory is `<project directory>/.letify-python`, so the interpreter and its standard library travel inside the archive along with `.venv`. An explicit `UV_PYTHON_INSTALL_DIR` still wins; if its external interpreter is absent on the next VM, archive validation falls back to sync. System Python interpreters remain system dependencies and are validated on restore. Archive reuse requires the same absolute project path and a compatible system image as well as the same environment key and platform.

Otherwise the sync step sets `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR` and `UV_TOOL_DIR` under `<workspace root>` for `uv sync` and `uv pip install`, unconditionally: not only when the provider's `persistence` is `persistent`, and not only when it sets no `env_root`. An `Env.vars` entry naming one of the three wins over this rule for that variable.

`UV_PYTHON_INSTALL_DIR` is the exception: it follows the project directory whenever the provider sets an `env_root`, because the interpreter belongs with the `.venv` it serves and a workspace root is not always a filesystem one can be unpacked on. Modal's workspace root is a Modal volume, measured as supporting no hard link at all: a link inside it fails with `EPERM` and a link from it to the sandbox disk with `EXDEV`. So `uv sync --python 3.13` on a sandbox whose image carries 3.12 downloaded a managed interpreter into the volume and failed with `error: Operation not permitted (os error 1)`, which named neither the directory nor the reason. The archive case already placed it there, for its own reason, so this makes the two agree.

On a runtime with a persistent workspace root the cache outlives a container rebuild along with the projects built from it. On an ephemeral provider the cache is filled once per runtime wherever it lives and discarded with it, but it is still written under the workspace root rather than the home directory, because the workspace root may be the only writable path.

letify never deletes from the cache. The first sync on a runtime fills `<workspace root>/uv-cache` once, and a cache uv already had elsewhere is left in place. `uv cache prune` run with the same `UV_CACHE_DIR` removes entries no lock file needs any more; a file still hard linked from a `.venv` keeps its disk blocks until that `.venv` is removed as well.

### Interpreter check <!-- id: interpreter-check -->

> A worker whose Python major.minor differs from the local process fails the session start with both versions named, before any call is sent.

The worker reports `sys.version_info[:2]` in its ready line. After the environment step, the local side compares it with its own `sys.version_info[:2]`. A difference raises `InterpreterMismatch`, naming both versions and saying that cloudpickle's bytecode cannot run across them. It is not retried, because a fresh runtime builds the same interpreter. The check applies to every provider that builds its environment, and to an account that sets `python`. It does not apply to the local provider.

### Module shipping

> Modules in the lock file are installed remotely by name. Modules named by `Env.ship()` are materialized on the runtime and imported by name.

A package the lock file names is installed in the runtime and referenced by name. A package it does not name, such as the project's own code or an editable install, travels with the call when named in `Env.ship()`.

A module named in `Env.ship()` is placed on the runtime inside the workspace root under `<workspace root>/modules`, and that directory is added to the worker's `sys.path` and `PYTHONPATH` before deserializing the call. Because the module is importable by name on both the local process and the runtime, functions, classes and objects from that module travel by reference rather than by value.

Importing the shipped module inside the declared function's body (`from package import name` or `import package`) succeeds because `<workspace root>/modules` is on the interpreter's `sys.path`. Class identity across local arguments and runtime imports is preserved: a class passed as an argument and one imported on the runtime resolve to the same object in `sys.modules`, so `isinstance` and `issubclass` hold.

A child process the body starts with `multiprocessing` (including the `spawn` and `forkserver` start methods) or `subprocess` finds the shipped module because `<workspace root>/modules` is set on `PYTHONPATH` in the process environment. On a one-shot channel, the driver script materializes the shipped module files under `<workspace root>/modules` and puts that directory on `sys.path` and `PYTHONPATH` before deserializing the call payload.

The files of a shipped module are collected from the local filesystem through the module's `__file__` or `__path__`. Python source files (`.py`) and package data files are included. Directory entries named `__pycache__`, `.git` or `.venv`, compiled Python bytecode (`.pyc`, `.pyo`), temporary and editor swap files are excluded.

Shipped files are transferred through the content addressed blob store under `<workspace root>/data/blobs`, reusing the digest cache and chunked pipeline transfer. Missing blobs are placed before the call runs. When all files of a shipped module already exist in the runtime's blob store from a prior call, zero file bytes are transferred and the cached blobs are linked into `<workspace root>/modules`. Every path written for shipped modules stays inside `<workspace root>/modules`.

Limits:

1. A module or package containing a compiled extension (`.so`, `.dylib`, `.pyd`, `.dll`) is refused at collection with `ConfigError`, naming the module and the compiled extension path. Compiled extensions are platform specific and must be installed via the lock file in the runtime environment instead.
2. A module whose source files cannot be located on disk, such as a built-in C module, is refused at collection with `ConfigError`.
3. A shipped module whose import has side effects requiring resources absent on the runtime fails on the runtime with an import error reporting the module and the cause. There is no silent fallback to by-value serialization.

## Transport

> A `Shell` reaches its machine through a connection pipeline: several strategies are tried at once, the fastest acceptable one wins, and the winner is cached per account.

`Modal` and `Local` are not part of this. Modal is reached through the Modal adapter, described in [Modal adapter](#modal-adapter), with frames on a TCP connection through a Modal encrypted port as [Modal data channel](#modal-data-channel) describes, and Local starts its worker as a child process.

The measurements behind the order and the rules below are in [NETWORK.md](NETWORK.md#connection-pipeline-measurements).

### Connection strategies <!-- id: connection-strategies -->

> Four strategies, ranked. A lower rank wins whenever it is acceptable.

| Rank | Strategy | Needs |
|---|---|---|
| 1 | Forward SSH to the machine's address | an address the user's machine can reach |
| 2 | Connect back | a rendezvous, and an endpoint of the user's machine the remote can reach |
| 3 | TCP hole punching | a rendezvous, and NATs on both sides that allow a simultaneous open |
| 4 | Provider fallback | the provider's own path, such as `colab exec` and the Colab file API |

Forward SSH is first because it needs no remote agent and costs one connection attempt, and when it works it is a kernel TCP connection. Connect back is next: the remote dials an endpoint of the user's machine, so the connection is an ordinary TCP connection on both sides, with no simultaneous open to be allowed and no user space tunnel. TCP hole punching comes after it because a punched connection is kernel TCP too but asks both NATs to accept a simultaneous open, which many do not: the requirement is written down as REQ-2 of RFC 5382 because NATs that ignore it are common, and a measured Colab runtime drops the peer's SYN while passing a UDP pinhole in the same minute. The provider fallback is last because it is the slowest.

A strategy whose needs are not met is skipped, not attempted. A `Shell` with no rendezvous has only rank 1. Only a provider that can run a program on the machine has a rendezvous: `Colab`, `Kaggle` and `Elice`. A plain `Shell` has none, so it has forward SSH and nothing else, and a machine behind NAT is a `Tunnel` account with an agent, which is reached through letify-link and races no strategy ([Agent and pairing](#link-agent)). The connect back and TCP punch strategies stay for the providers that have a rendezvous, until letify-link replaces them ([letify-link as the default](#link-default)). An account with no `address` has no rank 1: forward SSH is skipped with the reason `no address`, and no SSH command is built for a guessed or empty address. `letify check` on such an account runs over the strategies that remain.

An account field that named a Tailcat address to connect to, `tailcat` or `tailcat_port`, is refused when its provider is built, with `ProviderUnavailable` naming the account and the field. On a `tunnel` account the message is `<alias> names 'tailcat', but Tailcat was removed in 3.0. Run 'letify agent serve' on the machine, then 'letify login tunnel <alias> --connect letify-agent2:<token>' with the token it prints.` On any other kind it is `<alias> names 'tailcat', which is obsolete since 3.0. Delete it from <alias> in <config file>`, because those kinds reach their runtime without Tailcat and have no agent to set up. `tailcat_binary` only pointed at, or disabled, a Tailcat binary and so carries no connection intent: on any kind letify ignores it and prints one line per process per alias to stderr saying the field is obsolete since 3.0 and can be deleted from the config file. That is not a fallback, because the field selects nothing in 3.0. No other field of the removed tools is handled: letify 3.0 has no `auto_install` or QUIC account option to migrate.

An account reaches SSH on two ports when the machine publishes its SSH server under another port, such as a Docker container started with `-p 30501:8022`. `port` is the SSH server's port inside the machine, and the remote half of a punch splices its connections to `127.0.0.1:<port>`. `public_port` is the port forward SSH dials at `address`. Forward SSH uses `public_port` when the account sets it, and otherwise `port`, read through `port_command` when that is set. TCP punching always uses `port`.

Each stage is its own object behind a small interface, so a strategy can be added, removed or reordered by changing the subclass's list:

| Object | Owns |
|---|---|
| `Rendezvous` | sending a command to the remote side and exchanging addresses with it |
| `Strategy` | one way to connect: checking its needs, attempting, and returning a `Link` |
| `Link` | an established connection, used by both the worker channel and bulk transfer |
| `Probe` | a short measurement of a `Link` |
| `Pipeline` | running strategies, choosing one, and consulting the cache |
| `LinkCache` | remembering the winning strategy |

A `Shell` subclass differs from its parent only in its `Rendezvous` and its strategy list.

### Choosing a link <!-- id: choosing-a-link -->

> All applicable strategies start together. Among those that connect and pass the probe, the lowest rank is chosen, unless it is far slower than the fastest.

Strategies are raced rather than tried in turn, so a strategy that times out does not delay the others. Once the first strategy that can carry the probe connects, the pipeline waits a grace period of 2 s for lower ranked strategies before choosing.

A strategy that cannot carry the probe, such as the provider fallback, does not start the grace period when it connects. It is held back until every strategy that can carry the probe has failed, or until the race timeout of 180 s passes with none of them connected. A rendezvous that takes seconds, such as `colab exec` before a TCP punch, therefore runs inside its strategy's own attempt time, not inside the grace period.

Every connected strategy is probed: 30 round trips, then a warm-up transfer that is discarded, then 2 s of transfer in each direction. The warm-up is `min(2.0, max(0.5, 8 x round trip))` seconds, long enough for TCP to leave slow start, and it runs as a transfer of its own on the same connection so the congestion window it opens carries into the measured one. Without it the probe charges a far link for its own ramp: the window is fixed in seconds while the ramp is fixed in round trips, so at a 190 ms round trip more than half the 2 s is spent ramping and the reported throughput is the ramp average, while at 47 ms it is a seventh. A live Kaggle runtime measured up 5.0 MiB/s at 190 ms and up 46.1 MiB/s at 47 ms on the same account, and the throughput times the round trip is 0.95 MiB against 2.18 MiB, which is a window that never finished opening rather than a path that cannot carry more. A strategy whose probe is below the account's floor, [Link floor](#link-floor), is rejected outright, before any comparison between strategies. Of what remains, a strategy whose throughput in either direction is below 25% of the fastest connected strategy in that direction is rejected. The lowest ranked strategy that remains is chosen. When only one strategy connects, it is chosen without comparison, but it is still held to the floor: a single connected strategy below the floor fails the connection rather than being used because nothing else was available.

The probe of a letify-link session ([Sidecar interface](#link-sidecar) item 7) stops each stage on evidence, so a fast link is not measured for longer than it needs. The round trips stop at 10 when the median of the first half of the samples and the median of the second half differ by at most 10%, and otherwise continue to 30. After its warm-up a direction is measured for 1 s, and that is the result when its rate is at least twice the account's `min_mib_per_s`; otherwise the direction is measured for 1 s more, so a rate under twice the floor is judged on the same 2 s window as above. The warm-up is unchanged, and the two directions still run one after the other, because a direction measured while the other transfers is lower and would refuse links that clear the floor. The floor is applied to the resulting numbers as in [Link floor](#link-floor). The measurements are in the pull request `Perf: Stop the session probe when its numbers are settled`.

The race is not over until a link is accepted. A strategy rejected by the floor does not end it: when every connected strategy has been rejected, the grace period is dropped and the strategies still connecting are given the rest of the race timeout, then probed and held to the floor in their turn. Without this a fast strategy that connects a second later than a rejected one is closed unprobed, and the connection fails although an acceptable link was in hand. The connection fails only when every applicable strategy has settled, or the timeout passes, with nothing above the floor.

Strategies that lose are closed, including one that connects after the choice is made. Once the choice is made, every attempt still running is cancelled: the pipeline hands each attempt a cancel event and sets it, so a TCP punch stops waiting for its agreed start time and stops dialing within 0.1 s, and its attempt ends with a cancellation that is printed as cancelled rather than failed. An attempt that cannot observe the event, such as a provider call already in progress, runs to its end and is closed if it connects.

When only one strategy is applicable there is nothing to choose between, so it is used directly: it is not raced and not cached, and a failure surfaces at its first use. It is still probed and held to the floor, [Link floor](#link-floor), unless it cannot carry the probe, such as the provider fallback: a slow link is a failure whether or not an alternative exists to fall back to. A failed probe does not reject the lone strategy, because there is nothing to compare it against; only a probe that succeeds and measures below the floor does. When a race of two or more ends with one connected strategy, that strategy is still probed so the cache has throughput to compare against, but a failed probe does not reject it.

A `Link` that cannot carry the probe, such as the provider fallback, is left out of the throughput comparison. It is chosen only when no probed strategy remains, and it is never written to the cache, so the next connection races again. A probe that fails on a strategy in a race of two or more rejects that strategy. When no strategy connects, the error names every strategy with the reason it failed or was skipped.

Every connection decision is printed, one line per event, on stderr with the `letify: ` prefix the session start line uses, so the user's stdout stays clean. The lines are on by default. `Launcher(announce=False)` silences them together with the session start line. The wording is not fixed, but each line names the account and carries these facts:

| Event | The line carries |
|---|---|
| Race start | the strategies attempted, each skipped strategy with its reason, and that the fallback is held back when it is applicable. Forward SSH is named with the address and port it dials, as `direct_ssh (<address>:<port>)` |
| Lone strategy | the one strategy used without a race, forward SSH with its address and port as above |
| Strategy outcome | connected with the seconds since the race started, failed with the exception text, timed out, or connected after the choice and closed |
| Probe | round trip in ms, upload and download in MiB/s, or the probe error |
| Choice | the chosen strategy and why: the lowest rank within 25% of the fastest, the only one connected, or the fallback because no probed strategy connected. Each strategy rejected by the 25% rule is named with its upload and download against the fastest |
| Switch | a strategy that connected first replaced by the chosen one, such as `tcp_punch` replacing `connect_back`, a link to the same account connected again after it was closed, with the old and new strategy, and a fall back to the provider's own path |

### Link floor <!-- id: link-floor -->

> A slow link is a failure, not a fallback. A probe below the account's floor fails the connection rather than being used.

No relay path is offered as a built-in connection strategy: [Connection strategies](#connection-strategies) lists only forward SSH, connect back, TCP hole punching, reverse SSH and the provider's own path, none of which is a relay by design. Every strategy's probe is held to the same floor, so a path that turns out to be relayed is caught by what it measures rather than by what it is. A relay the user registers for letify-link is held to the same floor, as [Relay](#link-relay) says.

The floor is two numbers: a minimum throughput in each direction and a maximum round trip. The single default for every account in this pipeline is 10 MiB/s in each direction and 300 ms, `letify.transport.pipeline.LinkFloor.default`. There are no per-provider floor defaults. An account overrides either number with `min_mib_per_s` and `max_rtt_ms` in its configuration.

Colab's measured sustained best is 8.8 MiB/s up and 10.7 MiB/s down, so even that upload fails the 10 MiB/s floor. A Colab account therefore does not connect at all under the default floor and must set `min_mib_per_s` to be usable. The reported A100 session measured 2.6 MiB/s up and 0.1 MiB/s down at 177.4 ms round trip, also below the default floor. Measurements are recorded in [NETWORK.md](NETWORK.md).

A floor rejection whose round trip passes while one direction measures under a twentieth of the floor and the other reaches ten times it also names the cause this pattern signals. A link that establishes, answers 30 round trips at a healthy latency, and then carries almost nothing is not a slow path: a slow path is slow for the round trip too. A link that is merely slow is slow both ways. It is a network that lets a hole punched flow establish and then drops its bulk packets, which both strategies that punch run into while an ordinary outbound connection from the same machine stays fast. The rejection says so and names `reverse_ssh` as the strategy that does not punch, because a user who is told only the throughput has no way to tell this apart from a slow link.

A probe below the floor is rejected before the 25% comparison in [Choosing a link](#choosing-a-link), named with each direction or the round trip that failed and the floor it failed against. Each floor rejection names the account settings `min_mib_per_s` and `max_rtt_ms`. When every connected, probed strategy is below the floor, the connection fails with `ProviderUnavailable` naming each rejection, even if an unprobed provider fallback connected. All remaining connected links are closed. An unmeasured path must never win because measured paths failed the floor.

The floor also applies to the cached strategy tried alone, [Link cache](#link-cache), to the sole strategy left after a race of two or more, and to a lone applicable strategy, [Connection strategies](#connection-strategies). A cached floor rejection carries into the full race: if no measured link clears the floor, an unprobed fallback cannot bypass that rejection. A strategy that cannot carry the probe may still be used when no measurement has failed the floor, including when it is the only applicable strategy. Explicit `channel = "exec"` skips the pipeline and has no probe.

The floor binds `Shell` and its subclasses, including `Colab`. `Modal` and `Local` are not part of this pipeline, so the floor does not apply to them.

### Link cache <!-- id: link-cache -->

> The winning strategy is remembered per account and per network, so the next connection starts with it alone, but not forever.

The cache lives in `~/.letify/accounts/<alias>/link.json`. It records a format version, the strategy, the probe results, a network fingerprint (the local machine's public IP address and the name of its default route interface), and when it was written. A file in an older or unrecognised format is ignored and the full race runs, rather than being read with the wrong field meanings.

On the next connection the cached strategy is attempted alone, provided it was written within the cache's time to live, 1 hour by default (`letify.transport.pipeline.CACHE_TTL_SECONDS`). When it connects, its probe clears the floor, [Link floor](#link-floor), and its probe is at least 50% of the cached throughput in both directions, it is used. Otherwise, when the fingerprint differs, or when the entry is older than the time to live, the full race runs and the cache is rewritten. A fingerprint whose public IP address could not be learned matches nothing, so the race runs.

Expiring the cache is what lets a strategy that has become faster since the last choice, such as a direct address that only recently became reachable, win back the connection: without it, a fingerprint match alone would keep the pipeline on the same cached strategy indefinitely, which is how an account could stay on a slow path over a link a direct connection could have used.

The cache's decisions are printed as the race's are, in [Choosing a link](#choosing-a-link): the cached strategy tried alone with its cached throughput, then accepted, or rejected with the reason (below the floor with the numbers and the floor, below 50% of the cached throughput with both numbers, failed to connect, probe failed, the network fingerprint changed, or the entry is stale), and every rewrite of the cache with the strategy written.

The public IP address is learned from the same STUN servers the punch uses. The default route interface is read from `/proc/net/route` on Linux, `route -n get default` on macOS and `Get-NetRoute` on Windows.

### Rendezvous <!-- id: rendezvous -->

> Hole punching needs a way to start a program on the remote side and swap addresses. For Colab, Kaggle and Elice the provider layer fills that role; a machine behind NAT runs `letify agent serve`, which needs no rendezvous because its session is carried by letify-link.

| Provider | Rendezvous |
|---|---|
| `Colab` | the provider layer: `colab new` creates the runtime and `colab exec` runs the remote half |
| `Elice` | the provider layer: `eci` launches or starts the machine, and the remote half runs over forward SSH to its public IP |
| `Tunnel` with an `agent` | `letify agent serve`, reached through the signalling service ([Agent and pairing](#link-agent)) |
| a plain `Shell` | none: it has forward SSH only |

Colab, Kaggle and Elice never need an agent. Their create and open step is what puts letify's remote half on the machine.

Both sides learn their public mapping from STUN servers reached over TCP on port 443, because networks that restrict outbound ports usually still allow 443. A punch starts at a time both sides agree on through the rendezvous. Each side connects from its bound port to the other's mapping and listens on the same port, so whichever direction's SYN arrives first completes the connection.

The window has to cover the rendezvous, not just the agreed start. The start time is fixed before the rendezvous is sent, and the rendezvous takes as long as it takes: for a Colab runtime it is a `colab exec` that also starts an SSH server, bounded only by the 120 s connect timeout. The remote side reaches the agreed time while the answer is still travelling back, so the user's side begins later by the return trip. A window of 15 s therefore closed on the remote side before the user's side had begun whenever the rendezvous was slow, which is why the same account punched in 10.7 s one day and reported `did not connect in time` the next. The default window is 150 s, longer than the 120 s connect timeout, so the two sides overlap however long the rendezvous takes.

The remote side also reports `punch_until`, the time on its own clock at which it stops, and the user's side stops then too rather than dialing alone for a window of its own. A punch that is already over fails at once and names that, instead of spending the window finding out.

A dial that is under way is left alone. Reissuing it on a fresh socket would send more SYNs, but it closes the half open socket that holds the port pair, and that socket has to still hold it when the peer's SYN arrives for a simultaneous open to complete. The kernel's own retransmission of the SYN keeps the mapping warm without giving up the port pair. Only a dial the kernel has already refused is repeated.

Every socket in a punch is bound with `SO_REUSEADDR`, and with `SO_REUSEPORT` where the platform has it, so the STUN connection, the listener and the connecting socket share one port. Both sides may complete a connection in each direction. The user's side takes the first connection that completes and writes a hello carrying a 16 byte token the two sides agreed on through the rendezvous. The remote side keeps the connection on which that hello arrives and closes the others.

A dial the kernel refuses at once is not a connection. This happens when the peer's SYN has already reached the listener and taken the port pair, so `connect` fails with `EADDRNOTAVAIL` before any packet is sent, and the socket then reports itself writable with no pending error. Such a socket is closed and the dial is repeated 0.2 s later, as a refused connection is, and the punch waits for the listener to hand over the connection the peer is completing.

A punch that ends with nothing connected names what happened to its dials, because a dial that is refused and a dial that goes unanswered have different causes and the message was the same for both. `ECONNREFUSED` on every dial means the SYN reached the peer's side and something there answered with a reset, so no amount of waiting will help: a network that resets the punch's SYN instead of accepting it cannot carry a TCP punch at all. A dial that stays unanswered means the SYN is being dropped, which a slow rendezvous or a closed window can explain. The error counts the outcomes it saw, so the two are told apart without a packet capture.

The dial is still repeated until the window closes even when it is refused, because the listener may yet receive the connection the peer is completing from its own side.

The remote side's punch window is 150 s, or the request's `window` in seconds when it sets one. A punch that does not connect within it, or fails with a refused or unreachable connection, is expected, because the strategies race and another one may already be carrying the session. The remote half then writes one line to stderr, `letify agent: TCP punch with <host>:<port> did not connect within <window> s`, or for a refused or unreachable peer `letify agent: TCP punch with <host>:<port> failed (<reason>)`, and no traceback. Any other exception in the punch or the splice keeps its traceback.

Every SSH command letify builds sets `HostKeyAlias=letify-<alias>`, `StrictHostKeyChecking=accept-new` and `UserKnownHostsFile=~/.letify/accounts/<alias>/known_hosts`. Building the command creates that account directory with mode 0700 when it is missing, because `ssh` creates only `~/.ssh` and otherwise cannot record the key: it prints `Failed to add the host to the list of known hosts` on every connection and never pins the key. A host key that differs from the recorded one still fails the connection.

A punched connection first answers the probe, then on request is spliced to the remote machine's SSH server, and SSH runs over a local forwarding port. The splice copies with `os.splice` through a pipe where the platform has it, which is Linux, so the bytes move between the two sockets inside the kernel. Every byte of a punched session crosses it, and the machine on the other end is often a two core VM, so a read into Python and a write back out costs real throughput there. A platform without `os.splice`, or a call it refuses, falls back to the read and write loop. A second SSH connection over the same link takes a spare socket from the same punch, and punches again only when the spares are used up. Next section.

A punch opens several sockets in one rendezvous, because each extra rendezvous costs about 10 s of lead time and one TCP flow over a long path carries a fraction of the path. The request names `count`, 1 when it is absent and at most 8, `PUNCH_SOCKETS` (4) when the strategy asks. Each side binds `count` local ports, learns a STUN mapping for each, and the request and the answer carry them as `mappings`, in order, with `mapping` still holding the first. Pair `i` is the user's port `i` and the remote's port `i`. It uses the token `token + bytes([i])`, so a hello written for one pair is refused by every other, and all pairs punch in the same window, each on its own thread. A pair that does not connect is absent, and the punch fails only when no pair connected. The remote side serves every connected socket as it serves one, each on its own thread, and its detached process stays until the last of them has ended, because the first one, which carries the probe, often ends long before a spare in use does. Every connected socket has `SO_KEEPALIVE` with `TCP_KEEPIDLE` 20 s and `TCP_KEEPINTVL` 10 s where the platform has them, so the NAT mapping of a socket waiting for its turn is not dropped. The strategy logs `tcp_punch connected <k> of <n> sockets in <seconds> s`. [PR #75](https://github.com/DarkPyonix/letify/pull/75) records the measurements.

A local port that letify binds for forwarding is chosen by the operating system, never fixed, because Windows reserves port ranges that vary by machine. The remote end of a reverse forward is chosen the same way, with `ssh -R 0:`.

The remote half of a punch or a reverse forward is one standard library Python module sent as source, so a Colab or Elice machine needs Python and nothing else. Through the provider layer it runs as a detached process that prints its answer and outlives the command.

Any remote helper letify starts and reads a line from, such as `ssh -R`, is drained the same way: the remote half keeps reading and discarding the rest of its output for as long as the process lives. A pipe holds about 64 KiB, so a helper whose output nobody reads blocks on its next write once that is full and stops moving bytes. That shows up as a link that connects and then measures far below the link it is carried over, because the stall begins partway through the first transfer. Draining also means the continuation that waits for the process cannot deadlock against a full pipe.

### Connect back <!-- id: connect-back -->

> The remote dials an endpoint of the user's machine and hands over the connection, so neither side has to punch.

A hole punch asks both NATs to do something they may refuse. When the user's machine is reachable at some address and port, nothing has to be punched at all: the remote makes an ordinary outbound TCP connection to it, and that connection carries the session. The remote can always dial out, because that is how the rendezvous reached it.

The endpoint comes from the account:

```toml
[lab_behind_nat]
kind = "colab"
connect_back = { address = "gpu.example.edu", port = 20130 }
```

`address` may be omitted, and then the address the STUN server reports for this machine is used, which is right when the port is forwarded to it but the name is not known. The port is the one the remote dials; the listener binds the same number locally, because a forward that changes the port cannot be guessed. [Asking the NAT for a mapping](#asking-the-nat-for-a-mapping) can supply both at run time instead.

The strategy binds and listens on that port, then sends a `connect_back` rendezvous request naming the endpoint and a 16 byte token. The remote dials the endpoint, writes `LETIFY-PUNCH1` and the token, and then answers the probe and splices to its own SSH server exactly as a punched connection does, so the link type and everything above it are unchanged. The user's side accepts connections until one presents that hello, closes the others, and uses it.

One connection carries one SSH session, as a punched one does, so a second session asks the remote to dial again: the strategy keeps its listener and sends another `connect_back` request with a new token. That is what lets a placement spread over several connections, [Several connections at once](#parallel-placement), on a link made this way, and without it the link would carry one session and nothing could be parallel on it.

The token is required rather than cosmetic: a port reachable from outside can be connected to by anything, so a connection that does not present it is closed and the listener keeps waiting. Each dial carries its own token, so a connection meant for one session is never taken for another. The window is the race timeout, and a connection the remote makes after the choice is closed like any other late arrival.

This is the passive candidate of RFC 6544's three. Forward SSH is the active one, and the TCP punch is the simultaneous open one. letify tries all three where their needs are met, which is why a network that refuses one can still be reached.

Reverse SSH is kept because it asks for something different: it needs an SSH server on the user's machine and installs a key for it, while connect back needs only a port letify can listen on.

### Asking the NAT for a mapping <!-- id: asking-the-nat-for-a-mapping -->

> Three standard protocols let a host ask its NAT to forward a port to it. letify asks, and uses the answer as a Connect back endpoint.

A NAT that will not pass a simultaneous open may still hand out a forwarding on request. Three protocols do this and letify tries all of them, because which one a device speaks is not knowable in advance:

| Protocol | Reached at | Shape |
|---|---|---|
| PCP, RFC 6887 | the default gateway, UDP 5351 | binary, version 2, `MAP` opcode |
| NAT-PMP, RFC 6886 | the default gateway, UDP 5351 | binary, version 0, opcode 1 for UDP and 2 for TCP |
| UPnP IGD | found by SSDP on UDP 239.255.255.250:1900 | SOAP `AddPortMapping` over HTTP |

PCP is asked first because it supersedes NAT-PMP and the two share a port, so a PCP request to a NAT-PMP only device is answered with `UNSUPP_VERSION` rather than silence. NAT-PMP follows, then UPnP, which costs a multicast discovery and two HTTP requests.

The gateway is the default route's next hop, read from `/proc/net/route` on Linux and from the routing table the platform offers elsewhere. A request asks for a lifetime of 3600 seconds and for the external port to equal the internal one, which a device grants when it is free and otherwise answers with the port it chose. Nothing is retried beyond the per-protocol timeout of 1 s, because a device that does not answer in a second on a local link does not speak the protocol.

A mapping is released when the link closes, with the same protocol and a lifetime of zero. A mapping letify did not create is never touched, and a lifetime is never extended beyond the session.

The answer is an address and a port, which is exactly what [Connect back](#connect-back) needs, so a successful mapping makes that strategy applicable on a machine whose account declares no endpoint. The asking happens inside the attempt rather than in the applicability check, because the check runs for every strategy before the race begins and a round trip to the gateway there would be added to every connection. Connect back is therefore applicable whenever a rendezvous exists and either an endpoint is declared or asking is allowed, and an attempt with nothing to use fails at once with `no connect_back endpoint is declared and the NAT offered no mapping`. An account sets `port_mapping = false` to stop letify asking, for a network where the request is unwelcome. The result is remembered for the session only: a mapping is not written to the link cache, because the next run may be on another network.

Where asking is turned off and no endpoint is declared, the strategy is skipped with `no connect_back endpoint`, which is a different message from the attempt's, so the user can tell "letify did not try" from "the network does not do this".

### letify-link <!-- id: letify-link -->

> The 3.0 connection layer: one Rust library that rendezvouses, punches, manages paths and runs an encrypted session, so frames never depend on which path carries them.

letify-link is the default connection layer. An account with no `link` option carries its channel over letify-link. The switch is the account option `link` in `~/.letify/accounts/` or `.letify/config.toml`, read by `letify.transport.linkchannel.letify_link_enabled`: no `link` key or `"letify-link"` is on, `"ssh"` is the explicit opt-out, and any other value is refused by name. A Colab account that sets `channel = "exec"` and no `link` key keeps the exec channel, because that choice names a channel with no session. With `link = "ssh"`, the connection pipeline, the strategies it races, the runtime installers and the ssh data path are those of 2.11.x, and no `letify-link` binary is started or required. QUIC and the ssh data path stay in the code until they are removed. The one other entry point is `letify agent serve` with a `letify-agent2:` token for `letify login tunnel`, which a user has to ask for by running it. The experiments in [ROADMAP-3.0.md](ROADMAP-3.0.md) decide the later steps: in 2.12 the tunnel moves onto letify-link, in 2.13 letify-link becomes the default, and in 3.0 Tailcat is removed and letify-link replaces QUIC over a punched UDP pair, which 3.0 removes, and the ssh data path of `PersistentChannel` in [Channels](#channels). Until then those sections describe what the code does. [Link floor](#link-floor), [Choosing a link](#choosing-a-link) and [Link cache](#link-cache) stay in force.

`letify-link` is a Rust crate in `letify-core/` with a Rust API that an application links directly and runs in its own process. In-process use is required because iOS cannot spawn a second process. The `letify-link` sidecar binary is letify's binding of that crate for the pure-Python package, described in [Sidecar interface](#link-sidecar). The crate is a user-space overlay with no TUN device, because Kaggle and Backend.AI containers lack `CAP_NET_ADMIN`: nodes have stable identities and open streams to each other, and an existing service such as sshd is reached by forwarding a stream to a local port. The crate owns four things: rendezvous, path discovery and punching, path management, and the secure session. The letify protocol above it (frames, the worker channel, transfers, takeover) sees one reliable, ordered, encrypted stream per channel and does not know which path carries it.

Terms used below. A **path** is one transport route between two nodes: one TCP connection or one UDP address pair. A **subflow** is a path that the session uses at this moment. A **session** is the encrypted, multiplexed connection between two nodes. A **node** is one end, identified by a key. A **sidecar** is the `letify-link` executable that the Python package starts. The **resume window** is how long a session waits for a new path before it ends.

#### Why a session of our own <!-- id: link-why -->

> No single transport carries every network measured, so the session sits above the transports.

| Observation | Source |
|---|---|
| A TCP punch to Colab Pro measured 31 MiB/s up and 31 MiB/s down at 84 ms. A UDP path through Tailcat, since removed, measured 1.5 MiB/s up and 0.1 MiB/s down and was rejected (2026-10-29). | [NETWORK.md](NETWORK.md) |
| Two Kaggle VMs dropped every TCP SYN for 45 s and passed no UDP datagram in 30 s (2026-10-13). Neither transport reaches that pair. | INTENT, N10 |
| One TCP flow on a Backend.AI container caps near 2 MiB/s from loss at 185 ms. Four punched sockets raised Colab Pro upload from 5.1 to 12.6 MiB/s. | [Rendezvous](#rendezvous) |

TCP carries the networks that pass a simultaneous open, and UDP carries those that pass only datagrams. QUIC migrates a connection only between UDP paths and cannot carry TCP subflows, so a QUIC connection cannot be the session. The session is a Noise session that runs over either transport and over several paths at once. The cost of this choice is measured in M2: head-of-line blocking of many streams over TCP subflows, compared with QUIC streams.

#### Library API and embedding <!-- id: link-embedding -->

> The crate is a library an application links. It owns no runtime, and a node is the pieces the embedder holds.

1. **Public surface.** The crate root re-exports what an application needs: `Identity`, `NodeId` and `PeerPolicy`; `Session`, `Stream` and `Config`; `Acceptor`; `PathManager` with `Candidate` and `PathKinds` (the return type of `PathManager::kinds`); and the modules `rendezvous`, `record`, `stun`, `observe`, `punch`, `driver`, `policing`, `udp`, `tcp` and, with the Cargo feature `relay`, `relay`. The sidecar protocol is also public, as the module `sidecar`, so another embedder can reuse it. `Session::close_when_revoked` is part of the surface, see Session item 9.
2. **No `Node` object.** A node is an `Identity`, an `Acceptor` for incoming transports, and a `PathManager` or a `Session::connect` for outgoing ones. The embedder owns them and decides their lifetime.
3. **The caller owns the runtime.** The crate never creates a tokio runtime and never blocks a thread. Every function is async, and the tasks that a session, a path manager or a relay start are spawned with `tokio::spawn`, so they run on the runtime that is current at the call. An embedder with its own runtime calls the crate from inside it (`handle.spawn`, or inside `handle.enter()`). An embedder with no runtime builds one and keeps it alive while it holds a session; the sidecar does so. A runtime that the crate creates for C callers belongs to the future `letify-link-ffi` crate.
4. **Start and stop.** Start is: load or generate the `Identity`, build the `Acceptor`, then accept transports or start a `PathManager`. Stop is: `Session::close` (it writes the queued frames first), drop the `PathManager` (it aborts its dialers), and last shut the runtime down. Dropping every handle of a session ends it. A relay stops when its `run` task is dropped.
5. **Crate types.** The crate builds as an `rlib`. It does not set `staticlib` or `cdylib`, because they would export nothing: a C ABI needs `extern "C"` functions and a header, and those belong in a separate `letify-link-ffi` crate, added when an embedder needs one. That crate would own the runtime of item 3. The crate is pure Rust, with rustls on the ring backend.
6. **Every type is nameable.** A type that appears in the signature of a public function or method is nameable from the crate root or from a public module, so an embedder can store a value in a struct field. The crate sets `#![deny(unnameable_types)]` and a test names `PathKinds` from the root, which pins it.
7. **Platforms.** CI builds and tests the crate on Linux, macOS and Windows, and checks that it compiles for `aarch64-apple-ios` and `aarch64-linux-android`, as [Versioning and releases](#versioning) says. The mobile checks are a separate job that does not gate a release. [NAT traversal](#link-nat) item 7 gives the Windows socket behaviour.

#### Session <!-- id: link-session -->

> Noise IK, then encrypted frames with their own stream multiplexing, independent of the transport.

1. **Handshake.** Noise_IK with X25519, ChaCha20-Poly1305 and BLAKE2s. `snow` runs the primitives through its `ring-accelerated` resolver: X25519 and ChaCha20-Poly1305 come from `ring`, which rustls already links, and BLAKE2s from snow's own implementation. The wire format is the same as with snow's default resolver. The initiator knows the responder's static key before it connects, because the bootstrap exchanged both public keys. A node that does not hold a peer's key refuses the handshake. There is no certificate and no token: the key is the peer's identity.
   - **Version range.** A plaintext header before the first handshake message carries the lowest and highest protocol version the initiator supports, 16-bit integers. The header is not secret. It is authenticated by binding it into the Noise prologue, so a tampered range fails the handshake. The responder answers with the highest version both support. When none is common, it refuses with the four bytes `LLNK` and the status 1, then its own range as two 16-bit integers, and nothing else: the refusal carries no text, so it does not fingerprint the build. Mixed versions coexist during a rollout.
   - **Protocol versions.** `PROTOCOL_VERSION` is 2, and `Config::default()` supports versions 1 to 2. Version 2 adds three things and changes nothing else: the responder instance id below, the version 2 join of item 4 and the unknown session refusal of item 5. A session of version 1 has exactly the wire of letify-link 3.0. A 3.0 node supports version 1 only, so a 3.0 node and a 3.1 node agree on version 1 and behave as two 3.0 nodes: the 3.0 node never sends or receives a refusal, and a join of such a session waits as item 4 says. Two 3.1 nodes agree on version 2. The addition rides on the version number and not on a separately negotiated extension, because message 2 must have the length that the initiator expects for the chosen version (a 3.0 initiator refuses a message 2 payload that is not 14 bytes), and the version is the one value both sides already agree on before message 2 is written.
   - **Responder instance.** In version 2 the payload of message 2 carries a 32-byte instance id after the reorder bound, 46 bytes in all. An `Acceptor` draws its instance id at random when it is created and sends it in every session it accepts. A standalone `Session::accept` draws one for its own session. The id stands for the responder's table of sessions, which a process that starts again does not have, so a process restarted with the same key and port has a new id. Both sides keep the id as the session's responder instance. It travels encrypted, and a join shows only a per-join tag of it (item 4), so an observer cannot tell two joins to one responder apart by it.
   - **Identity proof.** Noise authenticates only the X25519 static key. The initiator's ed25519 node id travels in the encrypted payload of the first handshake message. The responder checks that the Montgomery form of that node id equals the static key that authenticated, and only then applies its allow list or callback ([Identity](#link-identity)). A node id that does not match is refused as a failed handshake.
   - **Receive window.** Each side advertises its per-stream receive window in its handshake payload. A stream sender may have at most that many bytes outstanding. Credit returns as the reader consumes data.
   - **Reorder bound.** Each side advertises the byte bound of its reorder buffer in its handshake payload, as Session item 4 says.
   - **Keepalive interval.** Each side advertises its keepalive interval in its handshake payload, in milliseconds, with 0 meaning off. [Paths and the path manager](#link-paths) item 5 says how the two values combine.
   - **Session id.** The session id is the first 16 bytes of the handshake hash. Both sides compute it and `Session::session_id` returns it to the embedder. It is never sent after the handshake, because a passive observer can compute it from the two handshake messages.
   - **Key confirmation.** Message 2 alone does not show the responder that the initiator holds the ephemeral key, so a recorded message 1 could be replayed to make the responder do the work of a handshake and report a session. After reading message 2 the initiator therefore sends one confirmation record of 64 bytes: the AEAD seal, under the initiator-to-responder key with the reserved nonce 2^64 - 2, of the 16-byte tag `letify-confirm-1` followed by a random 32-byte join secret. The responder returns the session, and the acceptor reports it, only after this record opens and the tag matches, within the handshake timeout. Otherwise the transport is closed. A stolen responder static key still lets an attacker pose as any initiator to that responder (key compromise impersonation), which no confirmation prevents. The relay handshake of [Relay](#link-relay) item 7 uses the same exchange.
   - **Half-open handshakes.** `Config::max_half_open` (default 64) caps the transports an `Acceptor` is reading at one time, from the first byte to the moment it routes the transport or returns the session. A transport that arrives over the cap is closed at once and reported as `Error::Handshake`.
   - **Join secret.** The join secret of the confirmation record is known to both sides and to nobody else. It authenticates the join tokens of Session item 4, Joining.
2. **Streams.** Each stream has an id, ordered delivery, its own flow-control window and a close that is separate from the session's. The worker channel, a transfer and a probe each use their own stream. A stream can be opened by either side.
3. **Sequencing.** Every session frame carries a 64-bit sequence number. The receiver delivers in order and holds frames that arrive early. A frame is kept by the sender until the receiver acknowledges it in the session ack of item 4. The sender caps unacknowledged frames at 2048 regardless of their size, so no subflow can run further ahead than the anti-replay window.
   - **Records.** A frame travels in one record: a length (2 bytes), the key epoch (2 bytes), an explicit 64-bit nonce, and the ciphertext. Within an epoch the nonce counter never resets, resumption included. A new epoch has a new key (item 8), so its counter starts at 0. A retransmitted frame is encrypted again under a fresh nonce.
   - **Anti-replay.** Each direction and each epoch keeps a window of 8192 records: the highest accepted nonce and a bitmap of those below it. The check runs after authentication. A replayed or too-old record is dropped silently and counted.
   - **Close.** When the last handle to a session closes, the session sends a Close frame, and the peer ends its streams with `Closed`. The Close frame may carry a reason, see item 9.
   - **Local close.** `close()`, `close_with_reason()` and a close by revocation end the waits on the closing side as the peer's Close frame ends them on the other, at once: a pending and every later `accept_stream()` returns `Closed`, a pending read on an open stream returns end of stream once its buffered data is read, and a pending or later write fails with a broken pipe.
4. **Subflows.** Scheduling is pull based, as MPTCP's per-subflow windows are. A subflow's writer takes the next pending frame when that subflow's in-flight bytes are under its window (default 2 MiB), so a faster subflow carries proportionally more without a rate estimate. The receiver reorders by sequence number. The multi-socket punch of [Rendezvous](#rendezvous) becomes several TCP subflows of one session instead of several SSH connections.
   - **Two levels of acknowledgement.** The subflow ack frees a subflow's window and the session ack frees the retransmit buffer. The receiver counts the bytes of sequenced frames that arrive on each subflow, duplicates and late records of a left epoch (Session item 8) included, and returns that count on the same subflow inside its Ack frame, next to the cumulative session ack. The sender computes a subflow's in-flight bytes as the bytes it wrote to the subflow minus the count the subflow ack returned. A subflow's window therefore measures that subflow alone, and a frame that a slow subflow delays does not hold the windows of the fast ones. The session ack (the highest sequence below which every frame was delivered) alone decides what leaves the retransmit buffer, so resumption in item 5 is unchanged.
   - **Receive buffer.** The receiver holds frames that arrive ahead of a gap in a reorder buffer bounded in bytes by `max_reorder_bytes` (default 64 MiB). Each side advertises the bound in its handshake payload, in KiB. The sender never lets its unacknowledged bytes exceed the peer's advertised bound, so a slow subflow cannot make the receiver buffer more than the bound, and the stream writers wait instead. The bound is a cap and not an allocation: the buffer holds only what the sender has in flight. A peer that exceeds the bound fails the session with a connection error.
   - **Unacknowledged limit.** The limit on the sender's unacknowledged bytes is `L = clamp(2 x R x T, max_unacked_bytes, min(max_unacked_ceiling, peer reorder bound))`. `max_unacked_bytes` (default 8 MiB) is the floor and `max_unacked_ceiling` (default 64 MiB) the ceiling. R is the sum, over the live subflows, of the best of each subflow's last 8 delivery rate samples (the samples of the bulk cap above), in bytes per second. T is the largest smoothed round trip among the live subflows that have one, in seconds. T is the slowest path's value because the cumulative session ack waits for the frames on the slowest path, so the ack delay of the session is about T, and a session that delivers R needs R x T bytes in flight to keep delivering it. The factor 2 leaves room for the rate to grow, since a sample is one round trip old. The limit is recomputed on every subflow ack, at most once per 100 ms. It rises by at most a factor of 2 per recompute and falls by at most 1/8 per recompute, so a burst of low samples does not shrink it at once. A session with one subflow, or whose R x T stays under half the floor, keeps the floor, so its behaviour is as before. The ceiling bounds the sender's retransmit buffer and the peer's reorder buffer to 64 MiB, which a 160 MiB/s session at a 200 ms round trip needs at k = 2. `Config::mobile()` sets the ceiling equal to its floor, so the limit stays fixed there. `FlowSnapshot::max_unacked` reports the current limit, and the link trace prints it.
   - **Window of a UDP subflow.** A subflow whose transport reports its congestion window (a UDP path) has a window limit W that follows its own path: `W = clamp(min(cwnd, 4 x B x T), subflow_window, subflow_window_ceiling)`. cwnd is the congestion window the transport reports, B the best of the subflow's last 8 delivery rate samples and T its smoothed round trip. `subflow_window` (default 4 MiB) is the floor and `subflow_window_ceiling` (default 16 MiB) the ceiling. A fixed 4 MiB window holds a subflow to 4 MiB / T, which is 32 MiB/s at 124 ms and 15 MiB/s at 260 ms, below what the path carries (measured in the pull request of this change). The factor 4 lets a window-bound subflow double its window while cwnd allows, because a subflow held to its window delivers about window / T, and cwnd keeps the window from running ahead of the congestion controller. W is recomputed on every subflow ack of the subflow, at most once per 100 ms. It rises by at most a factor of 2 per recompute and falls by at most 1/8, as the unacknowledged limit does. The subflow's window rises by the amount W rises, and is cut to W when W falls, so a penalty (below) is not undone by a rise. A TCP subflow, and a UDP subflow whose transport does not report its window, keep the fixed `subflow_window`. The sum of the windows is still bounded by the unacknowledged limit L, which is bounded by the peer's reorder bound. `Config::mobile()` sets the ceiling equal to `subflow_window` (1 MiB), so a mobile subflow keeps a fixed window. A ceiling at or below `subflow_window` keeps the window fixed.
   - **Default windows.** `Config::default()` has `max_unacked_bytes` 8 MiB (the floor), `max_unacked_ceiling` 64 MiB, `stream_window` 32 MiB, `subflow_window` 4 MiB, `subflow_window_ceiling` 16 MiB and `max_reorder_bytes` 64 MiB. One stream carries at most `stream_window` per round trip, less the credit not yet returned (the receiver returns credit in halves of the window), so 32 MiB holds about 80 MiB/s at 200 ms. The limit L bounds the session to L per round trip: 44 MiB/s at 183 ms at the floor, more when L has grown. The 4 MiB subflow window lets a bulk cap of up to 2 MiB (half of it) cover 11 MiB/s at 183 ms on each subflow. A UDP subflow's window rises above 4 MiB as the next item says. `Config::mobile()` keeps its smaller values.
   - **Reinjection.** The sender sends the same frame again on another subflow when one frame blocks delivery. Let the blocking frame be the lowest unacknowledged sequence, sent on subflow S at time t. The sender reinjects when either condition holds, checked every 25 ms while frames are unacknowledged and on every acknowledgement:
     - S is stalled: the blocking frame has been outstanding on S for longer than k x the smoothed round trip of S, with k = 2 and the round trip floored at 20 ms.
     - S is slower: a stream writer waits (for credit or for room in the unacknowledged buffer), and the blocking frame has been outstanding on S for longer than k x the smoothed round trip of the fastest other subflow F that has free window, with the round trip of F below that of S and floored at 20 ms.

     The sender then puts every unacknowledged frame that was sent on S and is older than the same threshold back in the pending set, marked as not to be sent on S again. The writers of other subflows take them in sequence order under their own windows. The receiver drops the copy that arrives second by its sequence number. The smoothed round trip of a subflow is an exponentially weighted average (weight 1/8) of the time from writing a frame to the subflow ack that covers it. The original copy on S stays counted in S's in-flight bytes until its subflow ack arrives, so reinjection does not hide S's backlog from S's own window.
   - **Penalty.** When reinjection happens, the window of S is halved, down to a least of 2 chunks (96 KiB), at most once per 100 ms. Each subflow ack that covers n bytes then raises the window by n / 8, up to its window limit W, so a subflow that recovers regains its window over about 8 windows of acknowledged data.
   - **Joining.** A new subflow of a version 1 session opens with a plaintext prefix of 52 bytes: the magic `LLNS`, a 32-byte join token and a 16-byte challenge that the sender draws at random for this transport. A version 2 session opens it with a prefix of 68 bytes: the magic `LLNJ`, the join token, the challenge and a 16-byte instance tag, the first 16 bytes of HMAC-BLAKE2s keyed with the session's responder instance id (item 1) over the domain prefix `letify-link instance v1` and the join token. Both sides send the tag of the same responder instance, and a side that reads a tag that does not match refuses the subflow with `Error::Subflow`. Each side then sends an encrypted Hello that carries the highest sequence number received and the challenge it read from the other side, so a Hello is valid on one transport only. A Hello with another challenge, or whose nonce was already accepted, is refused. A listener that already read the prefix of the dialer sends its own prefix and its Hello in one write; two sides that add a subflow to each other send the prefixes first and the Hellos after reading them. An observer who copies a prefix onto its own connection therefore gets a challenge it cannot answer, and the genuine join still succeeds.
   - **Join token.** A join token is a fresh 16-byte random value followed by the first 16 bytes of HMAC-BLAKE2s, keyed with the join secret, over the domain prefix `letify-link join v1` and the random value. HMAC-BLAKE2s is the HMAC that the `snow` crate provides for the handshake's own hash, so no dependency is added. Every join carries a new token, so an observer cannot tell that two joins, possibly on two networks, belong to one session, and the session id is not on the wire. A token names a session only to the holder of its join secret: the acceptor checks the token against each live session of its table. A session has at most 8 joins in progress at the acceptor, and a ninth is refused with `Error::Subflow` until one ends.
   - **Waiting for registration.** A join can reach the acceptor before the session it names is in the acceptor's table, when its path is faster than the path that carried the handshake. The acceptor therefore waits for a session that owns the token, up to the handshake timeout, and then closes the transport with no reply and reports `Error::Subflow`. It waits for an `LLNS` join, which names no instance, and for an `LLNJ` join whose instance tag matches its own instance id. An `LLNJ` join with another tag names a session of another instance, which this acceptor can never have, and gets the refusal of item 5 at once.
5. **Path change.** When the last subflow dies, the session keeps its keys and its unacknowledged frames, waits for the path manager to supply a new path (TCP or UDP), runs a short resume exchange that names the highest sequence number received, and retransmits everything after it. Streams above see a pause, not an error. The resume window is a caller setting, and so is the byte bound on the unacknowledged frames kept for resumption. The library default window is 24 h, for clients that suspend. letify sets the window to its lease, so a session never outlives what the lease allows. When resumption is impossible (the window ended, the buffer bound was exceeded or the peer lost its state), the streams fail with a connection error that tells infrastructure failure from user code failure, as [Channels](#channels) requires. The caller may then open a new session.
   - **Unknown session.** A responder that restarted lost every session, and a joiner that only redials would wait out the whole resume window. In version 2 an acceptor that reads an `LLNJ` join whose instance tag does not match its own instance id replies at once with 68 bytes, the magic `LLNU` and an ed25519 signature by its node key over the domain prefix `letify-link unknown session v1` followed by the joiner's join token, challenge and instance tag, closes the transport and reports `Error::Subflow`. The joiner checks the signature against the node id of its peer, with the bytes it sent itself. A valid refusal fails the session at once with `Error::ConnectionLost("the peer no longer has this session")`, so every stream and every later `open_stream` and `accept_stream` returns that error, and the path manager stops redialing. A refusal that does not verify is a failed join (`Error::Subflow`) and the path manager redials as before, so a party that can answer the TCP dial but does not hold the peer's key cannot end a session. The signature covers the instance tag the joiner named, and the acceptor signs only for a tag that is not its own, so a refusal obtained from the genuine responder under a changed tag does not verify on the genuine join. The challenge is fresh per transport, so a refusal cannot be replayed onto another join. Signing costs one ed25519 signature per such transport, within the `max_half_open` cap.
   - **Tests.** `a_replaced_responder_fails_a_joined_session_within_a_second` cuts the only subflow of a path manager session through a proxy, replaces the responder by a new `Acceptor` with the same key on the same port while the old session stays open, and requires `ConnectionLost` within 1 s with `resume_window` at 3600 s. `a_refusal_signed_by_another_key_is_ignored` puts an acceptor with another key on the port and requires the session to stay up and to resume when its real responder returns. `a_join_that_races_its_registration_waits_and_succeeds` holds the handshake confirmation back until a join with the same instance arrives and requires the join to attach. The mixed-version tests require a version 1 only initiator and a version 1 only responder to make sessions and joins with a default node, and a replaced responder not to refuse a version 1 session.
6. **UDP paths.** A UDP path is a reliable, ordered byte pipe beneath the session over one punched UDP address pair, and the session uses it as a subflow like a TCP connection. letify-link builds it on quinn: one QUIC connection per UDP path, carrying one bidirectional stream, and that stream is the subflow's transport. quinn supplies loss recovery, pacing and BBR congestion control that a custom ARQ would have to rebuild.
   - **No identity in QUIC.** Each end presents a throwaway self-signed certificate and the connecting end accepts any certificate. This is safe because nothing relies on QUIC for identity or secrecy: the subflow preamble and every record on the stream are the session's own, and the Noise session authenticates and encrypts them. A node in the middle that terminates the QUIC connection cannot complete the Noise handshake or forge a record. A listener given a peer address serves only that address and refuses every other source; a listener given none serves any address.
   - **Presenting as HTTP/3.** The ALPN and the server name of the QUIC handshake are `UdpConfig` settings, `alpn` and `server_name`. The defaults are the ALPN `letify-link/udp/1` and the server name `letify`. A middlebox can derive the keys of a QUIC Initial packet from its destination connection id and read both fields, so a path that must look like web traffic sets `alpn = "h3"` and a host name a CDN serves, for example `cdnjs.cloudflare.com`. Both ends must use the same `alpn`, because the handshake is refused when they differ; the `server_name` is read by neither end, so it need not agree. `UdpPath::handshake()` returns the negotiated ALPN and the server name the listener saw. Nothing above changes: the stream still opens with the 4 byte magic and the Noise session still authenticates and encrypts every byte. The path remains a single QUIC stream and does not speak HTTP/3 frames, so the option changes what the handshake presents and nothing else. The option is not exposed as a letify setting.
   - **Congestion control and windows.** BBR. The windows are sized for 200 ms x 50 MiB/s, a bandwidth delay product of 10 MiB: the stream and connection receive windows are 16 MiB and the send window is 16 MiB, so one path can fill that rate at that round trip. The UDP socket asks for 8 MiB of send and of receive buffer, and the kernel may grant less.
   - **Death.** A UDP path is dead when its QUIC connection closes or has been idle for 30 s (a caller setting). QUIC sends a keep-alive every 10 s, so an idle path stays up when the session's own keepalive is off.
   - **Head of line.** A UDP path carries one stream, so a lost datagram holds the later bytes of that path until QUIC recovers it, as a lost TCP segment holds the later bytes of a TCP subflow. The M2 measurement compares four TCP subflows with one UDP path under loss.

7. **Stream scheduling.** Control latency must not depend on bulk load, because the worker channel (small control frames) and bulk transfers share one session. The session therefore does not keep one FIFO of frames. Each stream has its own send queue of frames that have no sequence number yet, and a writer assigns the sequence number at the moment it takes the frame, so sequence order is send order. The head-of-line bench `tests/udp_bench.rs` measures the effect; its numbers are in the pull request that adopted this rule.
   - **Priority.** A stream is `interactive` or `bulk`. The class is set when the stream is opened (`open_stream` opens an interactive stream, `open_stream_with(Priority::Bulk)` a bulk one) and may be changed with `Stream::set_priority`. It is a local choice and is not sent to the peer, so each side sets the class of its own sends. letify opens transfers as bulk and keeps the worker channel interactive.
   - **Order of service.** A subflow writer takes, in this order: frames that must be sent again (retransmission and reinjection), control frames (credit and the Close frame, which waits for every queue to empty), interactive stream frames, bulk stream frames. Bulk is served while no interactive stream has a frame queued, and by the starvation guard below while one has.
   - **Starvation guard.** An interactive stream that keeps its queue full must not hold bulk back for ever. While both classes have frames queued, the session counts the stream frames its writers take, and every tenth one is a bulk frame: nine interactive frames, then one bulk frame. Bulk therefore gets at least 10% of the stream frames, which is about 10% of the bytes when the frames are of equal size. When the bulk frame does not fit the cap of the writer's subflow, that writer takes an interactive frame instead and the next writer to take a frame tries bulk again, so the guard never holds an interactive frame behind a bulk frame that cannot be sent. With no bulk frame queued the count is zero. The test `bulk_is_not_starved_by_an_interactive_stream_that_keeps_its_queue_full` requires a bulk stream beside such a stream to reach 8% of the bytes of an 8 MiB/s throttled link.
   - **Deficit round robin.** Streams of one class take turns by bytes. A stream with queued frames joins the back of its class's ring with a deficit of 0. When its turn comes and its deficit is below the size of its next frame, the stream receives one quantum (the size of one full frame, 48 KiB plus the header) and moves to the back of the ring. Otherwise the frame is taken and its size is deducted. A stream with one small frame is served within one turn of every other stream of its class, and two bulk streams share the bandwidth by bytes.
   - **Queue bounds.** A stream queues at most 256 KiB of frames, and its writer waits beyond that. Interactive frames may use all of the unacknowledged limit and of the 2048 frame cap. Bulk frames may use 7/8 of each, so a full retransmit buffer of bulk frames cannot stop an interactive frame.
   - **Bulk in flight per subflow.** The frames a subflow has accepted wait in the transport before any frame taken later. To bound that wait, the bulk bytes in flight on a subflow (written and not covered by its subflow ack) are capped, and the cap is the smallest one that keeps the subflow's delivery rate, found by probing:
     - The cap starts at 4 frames (about 192 KiB), is never below 2 frames and never above half of the window of the subflow (in startup and in loss recovery, half of `subflow_window`, which a window that grew does not raise). A subflow with no bulk in flight always accepts one bulk frame.
     - The delivery rate is the subflow-acknowledged bytes divided by time, sampled over intervals of max(4 x the smoothed round trip, 150 ms), except in startup. Only an interval in which a bulk frame had to wait for the cap judges the cap.
     - **Startup.** A subflow begins in a startup phase. In startup the intervals are max(the smoothed round trip, 20 ms) long, one round trip. After each interval in which a bulk frame waited, the cap doubles, whatever the rate did, because the rate answers a cap one round trip late. An interval whose rate exceeded 1.25 times the best rate so far is growth, and it records the cap then in force. The first judged interval of a subflow also raises the cap to the best delivery rate of the session's other subflows that have left startup, times this subflow's smoothed round trip, when that is larger. Startup ends after 3 judged intervals in a row without growth. The cap is then set to the larger of 2 x the best rate x the lowest round trip and 2 times the cap recorded at the last growth, never above the cap reached, and the probing below continues from it in the held state with the trial shrink due at the next judged interval. During startup the cap is held to 3 x the best rate x the lowest round trip (at least the start cap) in place of the 8 x B x R bound below, because B comes from intervals that lag the cap. The cap value never exceeds half of the window of the subflow after startup, and half of `subflow_window` during startup, even when the window limit of a UDP subflow has grown, so the shrink trials below act on a cap the subflow can use and not on a value that doubled past the window.
     - After startup, while the rate exceeds 1.25 times the previous reference rate, the cap grows by a factor of 1.5. Otherwise the cap is held. After 6 held intervals the cap is tried at 0.75 times its value and kept if the rate stays above 0.9 of the reference, else the larger cap is restored.
     - Whatever probing says, the cap stays at or below 8 x B x R, where B is the best of the last 8 rate samples and R is the lowest time from writing a frame to its subflow ack over the last 10 s, floored at 20 ms.
     - A UDP subflow reports the congestion window (cwnd), the lowest round trip, and the packets sent and lost of its QUIC connection. The session reads them at most every 10 ms and takes the share of packets lost over intervals of 250 ms. While the connection lost a packet in the last second and the share is at most 10%, the cap of the subflow is max(the cap found by probing, min(cwnd + B x R, B x 150 ms)), never above half of `subflow_window`, where B and R are as above. Otherwise it is the probed cap. A lost datagram holds every later byte of the one QUIC stream until QUIC recovers it, and the session receives no subflow ack for those bytes in that time. A cap that is smaller than the bytes the path carries during recoveries (about cwnd and one round trip of rate) leaves the path idle, which is what the probed cap alone did under 2% loss. cwnd alone is not a cap, because BBR keeps it far above the bandwidth delay product on a path that overflows a queue, and a cap of that size queues a small message behind it. A share above 10% is a queue overflowing, where a larger cap only adds delay. B x 150 ms is the longest flight the cap allows, so a small message waits behind at most 150 ms of bulk at the delivery rate. A TCP subflow, and a UDP subflow whose transport does not report these, keep the probed cap.
     - The cap applies to bulk frames only: an interactive frame is bound by the subflow window alone, which the cap leaves room for. The wait of an interactive frame is then the time to send the bulk bytes already in flight, which is about the bandwidth delay product of the subflow and not the window.
   - **Measured bound.** The test `a_small_message_is_not_queued_behind_a_bulk_stream` measures a 64 byte message sent every 20 ms over a TCP subflow throttled to 8 MiB/s, first with the link idle and then beside a saturating bulk stream. It requires the median beside bulk to stay under the idle median plus 250 ms and the 90th percentile under the idle median plus 500 ms, where 500 ms is the time the session's 4 MiB of unacknowledged frames take to drain at 8 MiB/s. A message queued behind bulk waits for that drain, and a starved one fails the test after 10 s, so the bounds separate queueing from scheduler noise on a shared runner. The design target stays 4 x R + one frame time, 86 ms with R = 20 ms and a frame time of 48 KiB / 8 MiB/s = 6 ms; the test prints the 99th percentile and does not assert it, because the loopback socket buffers ahead of the throttle move it between 65 ms and 137 ms from run to run (see the pull request). The test `a_small_message_beside_the_bulk_stream_waits_for_the_round_trip_and_little_more` does the same over five subflows with a round trip of 180 ms and requires the median under the idle median plus 150 ms and the 90th percentile under the idle median plus 220 ms. `bulk_streams_share_bandwidth_fairly` requires two bulk streams to differ by under 20%, and `bulk_throughput_is_not_reduced_by_more_than_10_percent_by_fairness` requires a bulk stream beside an open, idle interactive stream to reach 90% of the rate of a 16 MiB/s throttled link.

8. **Rekey.** Each direction's key rotates with Noise's own REKEY, so no key protects a session for ever.
   - **Epochs.** Keys belong to an epoch, a number from 0 that every record header carries. Epoch 0 uses the keys of the Noise handshake. The key of the next epoch of a direction is `REKEY(k)` of the Noise specification (section 4.2), which is `ENCRYPT(k, 2^64 - 1, empty, 32 zero bytes)` truncated to 32 bytes. The session calls `rekey_outgoing` and `rekey_incoming` of snow's `StatelessTransportState`, so there is no key derivation of its own and no secret beyond the handshake's. The handshake payload carries no random bytes for it.
   - **When.** A sender rotates its sending direction before sealing a record when the epoch has sealed 2^32 records (`rekey_after_records`) or is 24 h old (`rekey_after`). Each direction rotates on its own, and each side decides for its own sends. 2^32 records of at most 48 KiB are 192 TiB, far below the 2^64 nonce space, so the limit bounds the wear of one key and not nonce reuse. A sender that has used epoch 65535 fails the session with a connection error.
   - **Announcement.** The sender first seals a `Rekey { next_epoch }` frame in the current epoch n, then calls `rekey_outgoing`, then seals every later record in epoch n + 1. The nonce counter of n + 1 starts at 0, which never reuses a (key, nonce) pair because the key is new. The `Rekey` frame is not sequenced. The sender keeps its sealed bytes and writes them on every subflow, ahead of the first record of epoch n + 1 on that subflow, so on each subflow the receiver sees the announcement before any record of the new epoch, and a subflow added later gets them in its Hello prefix.
   - **Receiving.** A receiver holds one incoming state and one anti-replay window. A record tagged with the current epoch n opens as usual. A `Rekey { next_epoch: n + 1 }` that authenticated in epoch n marks the switch as announced. The first record tagged n + 1 after that calls `rekey_incoming` once, starts the anti-replay window of n + 1 and makes n + 1 current. A record tagged n + 1 before the announcement, and a record tagged anything but n or n + 1, is dropped silently and counted, and changes no state, so a forged header cannot force a switch. After the switch a late record of epoch n is dropped and counted, and its plaintext length is added to the count of its subflow's ack, because the sender counted the frames it carried in that subflow's window (the count may include a few bytes of unsequenced records, which only makes the window free earlier). The sender's retransmission resends the sequenced frames in it in the new epoch, so a rekey costs one burst of retransmitted frames when records were in flight on other subflows, and none on a single subflow. A record of the current or the next epoch that fails to authenticate ends its subflow, as any record that fails to authenticate does.
   - **Resumption.** The epochs belong to the session, not to a subflow. The Hello of a new subflow states `epoch`, the newest epoch of the peer's keys that its sender has switched to. The Hello is preceded by the sealed announcements the sender still keeps, and is sealed in the sender's current sending epoch, so a receiver that missed an announcement with its dead subflow reaches the Hello's epoch first. An announcement the receiver already holds is skipped. A sender drops the announcements below the `epoch` of a peer's Hello.
   - **Tests.** `a_session_rekeys_after_the_record_limit` sets `rekey_after_records` to a small number and requires both directions to advance their epoch while a transfer arrives intact. `records_in_flight_across_a_rekey_are_recovered_by_retransmission` runs a transfer over several subflows through rekeys and requires every byte to arrive. `a_forged_epoch_header_does_not_switch_keys` injects a record tagged n + 1 before the announcement and requires the receiver to stay in epoch n. `a_session_resumes_across_a_rekey` replaces the subflow after rekeys and requires the transfer to finish. A unit test requires the rekeyed key to equal snow's REKEY output.
9. **Revocation.** A node that was accepted can be refused later.
   - **Close with a reason.** `Session::close_with_reason(reason)` closes like `close()` and carries the reason, UTF-8 and at most 256 bytes, in the Close frame. The peer's streams end with `Closed`, and `Session::close_reason()` returns the text on both sides.
   - **Runtime policy.** The clones of a `PeerPolicy` share one revoked set. `PeerPolicy::revoke(node_id)` refuses that node from then on, whatever the allow list or callback says, and `PeerPolicy::reinstate(node_id)` removes the entry.
   - **Where it applies.** A handshake from a revoked node is refused as before with `UnknownPeer`. A subflow that joins or resumes a session whose peer is revoked is refused with `UnknownPeer` and its transport closed. A session accepted under a policy closes with the reason `revoked` as soon as its peer is revoked in that policy, because the session watches the policy. `Acceptor::revoke(node_id)` revokes in the acceptor's policy and closes every live session it created to that node, at once. A revoked peer that has no subflow at that moment learns of it when its resume attempts are refused.
   - **Initiator sessions.** `Session::close_when_revoked(&PeerPolicy)` starts the same watch on any session, so an initiator session (from `Session::connect` or a `PathManager`) closes with the reason `revoked` as soon as the policy stops accepting its peer, compared on the canonical id. The embedder passes the policy of the node that dialed, the one it also gives its `Acceptor`, so one `Acceptor::revoke` or `PeerPolicy::revoke` ends both its accepted and its dialed sessions to that node. `PathManager::close_when_revoked(&PeerPolicy)` is the same call on the manager's session. A call checks the policy at once, so an already revoked peer closes the session at once. The watch holds a weak reference and ends with the session. Calls add up, and a revoke in any of the policies closes the session. A revoke of another node leaves the session open.

#### Paths and the path manager <!-- id: link-paths -->

> Start on the first path that answers, keep probing, move to a faster path, reconnect when a path dies.

The path manager runs inside the sidecar. Its rules:

1. **Start fast.** The session starts on the first path that completes the handshake, even if a better one is still being punched. A version refusal is plaintext and unauthenticated, so any path can forge one. It fails only the candidate that received it, which is dialed again, and the others go on. `PathManager::start` returns `VersionMismatch` only when every candidate has been refused that way and none has succeeded; otherwise it fails at the start timeout as before. **Staggered concurrent handshakes.** The first transport that a dialer delivers starts `Session::connect` at once. A transport delivered while a handshake runs waits, and starts its own handshake when the oldest running one has taken `handshake_stagger` (a `ManagerConfig` setting, default 1 s). So a candidate that accepts the connection and never answers (a black hole) delays the others by one stagger and not by `handshake_timeout` (30 s). The first handshake to complete is the session. Running handshakes are then cancelled and their transports closed, and their candidates dial again and join with `add_subflow`, which waits for the responder to register the session as the Acceptor item below says. Transports still waiting are not handshaken: they join as subflows, so a punched socket that can be dialed only once is not spent on a second session. A handshake that runs concurrently is a session attempt that the responder sees, so a handshake that outlives the stagger and then loses can show the responder one extra session from this node that closes at once; the stagger is long enough that a path with a round trip of a few hundred milliseconds does not cause that. A handshake that fails is handled as before: its candidate is dialed again.
2. **Probe in the background.** Every candidate path keeps being tried while the session runs. A candidate that completes the handshake is measured with the probe of [Choosing a link](#choosing-a-link): 30 round trips, a discarded warm-up, then 2 s of transfer in each direction.
3. **Move when faster.** When a probed path beats the current ones by the 25% rule of [Choosing a link](#choosing-a-link), it is added as a subflow, or replaces the current path when the transport type differs and the current path is the slower. In-flight frames are never lost by a move, because the session retransmits after a path change. The hysteresis rules below keep the session from flapping. Each value is a caller setting, and the default is given.
   - **Dwell.** No move for 30 s after the last switch.
   - **Confirmation.** A candidate must beat the current path by the threshold in 3 consecutive measurements taken 10 s apart. The threshold is 25% by default, and letify keeps it.
   - **No downgrade.** A move to a slower path happens only when the current path died or fell below the caller's floor.
   - **Kinds compete by their sum.** The selector compares paths of different kinds by the rate of the kind, which is the sum of the measured rates of its live subflows. Subflows of one kind share their kind's rate, so they do not displace each other and no `Preferred` event passes between them. A session spread over four TCP subflows moves to a UDP path only when that path alone beats the four together by the 25% rule, because the move closes all four. Comparing one UDP path against one TCP subflow made the idle lower bound of a single probe (16 KiB per round trip) close four subflows that together carried the session faster.
   - **Handover.** The old path stays open until the new path has carried acknowledged traffic, then closes.
   - **Kinds.** Every candidate has a kind: TCP, UDP or Relay (a path through a relay, see [Relay](#link-relay)). TCP and UDP are direct kinds. All candidates are dialed at once and every live one is a subflow, so the session starts on the first that answers and a slower kind joins as a subflow. When the selector prefers a path of another kind than the previous preferred path, the manager emits `Preferred`, waits until the new path has carried acknowledged traffic (an acknowledged frame or an answered probe), then closes every subflow of the old kind and emits `Lost` with the reason "moved" for each. A candidate closed this way is on standby: it is not dialed again while a subflow of the preferred kind is alive. When the last subflow of the preferred kind dies, every standby candidate is dialed at once and the session resumes on the first that connects, as Session item 5 says. No bytes are lost by a move, because the old subflows stay open until the new one has carried acknowledged traffic and the session retransmits what a closed subflow had in flight.
   - **Relay is the last resort.** A relayed path is preferred only when no direct path of any kind is live. While a direct subflow is live, the selector does not consider relayed paths. A direct subflow that carries acknowledged traffic (an acknowledged frame or an answered probe) replaces the relayed one at once: the manager closes every relayed subflow without the dwell, the confirmation or the 25% rule, emits `Lost` with the reason "moved" for each, and puts the relayed candidates on standby. They are dialed again when the last direct subflow dies. Promotion from a relay costs one closed connection and is always wanted, so it waits for nothing, even when the direct path is the slower one.
   - **Probe budget.** Background probes are rate limited so a long-lived session loses at most 2% of its throughput. The budget is 2% of the bytes the session carried over a sliding window (default 30 s), and never less than one probe (default minimum size 16 KiB). A probe may start while the bytes already spent on probes in the window are under the budget, so the spend never exceeds the budget by more than one probe.
   - **Active probes.** A subflow that carried no data for 5 s (a caller setting) is measured by a Probe frame: unsequenced filler bytes sent on that subflow. The receiver discards the filler, never delivers it to a stream, and answers with a ProbeAck that names the size. The sender takes the probe size divided by the time to the ProbeAck as the subflow's rate. That rate is a lower bound, because one small probe does not fill the path. Probe bytes count toward the subflow's measured throughput. At most one probe is in flight per subflow, and the manager starts at most one probe per measurement.
4. **Reconnect on death.** A path dies when its transport closes or when no record arrives for the dead time of item 5. The manager then restarts rendezvous for the paths that remain unknown and keeps the session alive as the Session item 5 describes.
5. **Keepalive.** Each path sends a session keepalive when it is idle, so a NAT mapping does not expire. The interval is a caller setting with a default of 15 s, and 0 turns the sender's keepalives off. Each side advertises its interval in the handshake, and a subflow is declared dead after 3 x max(own interval, peer interval) without a record, so a peer that pings rarely is not declared dead by a side that pings often. When one side advertises 0, the dead time uses the other side's interval. When both advertise 0, only a transport error kills a subflow. A keepalive is a Ping frame that carries a timestamp, and the peer answers with a Pong that returns it, so each subflow gets a round trip estimate. A client may lengthen the interval or stop keepalives while suspended and rely on resumption, as [Mobile and power states](#link-mobile) says. TCP subflows also set `SO_KEEPALIVE` with `TCP_KEEPIDLE` 20 s and `TCP_KEEPINTVL` 10 s, as the TCP punch does today.
6. **Policy stays with the caller.** The manager reports each path's measured rate and round trip. Whether a path is acceptable is the caller's decision. letify applies [Link floor](#link-floor) and the 25% rule.
   - **Below the floor.** The manager accepts an optional floor in bytes per second. A subflow whose measured rate stays below the floor for the confirmation rule (3 measurements 10 s apart), while another subflow is at or above it, is closed by the manager, and the manager emits `Lost` with the reason "below the floor". The manager does not redial that candidate for a back-off time (default 60 s). A sole subflow is never closed for being slow: the caller decides, and letify rejects a slow link at connect time through its Link floor.
   - **Preferred.** The `Preferred` event is advisory while every candidate is TCP, because all TCP subflows carry frames at once. It is a move when the new preferred path is of a different kind than the previous one, as Kinds says.
7. **Acceptor.** One listener serves many sessions. An incoming transport that starts with the subflow prefix is routed to the live session whose join secret authenticates its join token. A transport that starts with a handshake starts a new session, which is returned to the caller. A subflow whose token matches no live session waits for one, because a path with a shorter delay than the path that started the session delivers its join before the initiator's key confirmation has reached the listener, and a join dropped there would lose a punched socket, which is dialed only once. The wait ends when a live session owns the token, or at `Config::handshake_timeout`, and the transport is closed then. The waiting transport holds one half-open slot, as Half-open handshakes says.
8. **Events.** The manager reports `Added`, `Lost` and `Preferred` events without loss, however slowly the caller reads. It reports `Measured` events only while fewer than the event capacity (default 256) are unread, and drops the rest.

#### Mobile and power states <!-- id: link-mobile -->

> A client that is suspended, backgrounded or on battery keeps its session cheap and brings it back in under a second.

1. **States.** A client reports one of three power states. The state sets the keepalive interval of the session and the probing of the path manager. The values are caller settings and these are the defaults.

   | State | Keepalive | Probes |
   |---|---|---|
   | `Foreground` | `keepalive_interval`, 15 s | when a subflow was idle for 5 s |
   | `Background` | `background_keepalive_interval`, 120 s | when a subflow was idle for `background_probe_idle`, 60 s |
   | `PowerSave` | off | off |

   `Session::set_power_state(state)` sets the keepalive interval of the state. `PathManager::set_power_state(state)` does that and sets the probe policy of the state. A session starts in `Foreground`.
2. **Keepalive interval at run time.** `Session::set_keepalive_interval(interval)` changes this side's interval at once, with 0 for off. The session tells the peer in a KeepaliveInterval frame that every subflow sends, and a subflow added later sends it first when the value differs from the handshake's. The peer then computes the dead time of Paths and the path manager item 5 from the new value. A change also starts the silence timer of a subflow over, because a side that had keepalives off has heard nothing for as long as it liked. Answering a Ping is not a keepalive of this side, so a side in `PowerSave` still answers the peer's Pings, and a peer that keeps pinging a suspended client declares the silent subflows dead after 3 x its interval and waits for the client to resume.
3. **Probe policy.** `PathManager::set_probe_policy(policy)` replaces the idle time, the window and the size of the background probes of Paths and the path manager item 3. `ProbePolicy::off()` sends no probe. A probe in flight completes. The new policy applies from the next measurement.
4. **Resume now.** `Session::resume_now()` closes every subflow, healthy or not, because a session that was suspended cannot tell which of its subflows still reach the peer, and asks the path manager to dial every candidate at once with no backoff. A client calls it when the application returns to the foreground. The frames the peer has not acknowledged go out again on the first new subflow. `PathManager::invalidate_paths()` is the hint for a network change: it does what `resume_now()` does and also clears the candidates on standby and the floor back-off, because a new network may reach a candidate that the old one did not.
5. **Target.** A session whose subflows all died while the client was suspended resumes within 1 s at the 95th percentile of `resume_now()` on loopback. The test `resume_now_resumes_within_one_second_at_p95` measures 20 iterations, from the call to the first byte echoed over a stream of the session.
6. **Mobile profile.** `Config::mobile()` is `Config::default()` with `max_unacked_bytes` 4 MiB, `max_unacked_ceiling` 4 MiB, `max_reorder_bytes` 8 MiB, `stream_window` 2 MiB, `subflow_window` 1 MiB, `subflow_window_ceiling` 1 MiB and `keepalive_interval` 30 s. It holds less memory in flight and pings less often. The sender limits its unacknowledged bytes to the smaller of its own bound and the peer's reorder bound, so a mobile client that advertises 8 MiB keeps a server to 8 MiB.

#### Rendezvous trait <!-- id: link-rendezvous -->

> The library asks a trait to carry small messages between the two nodes before any path exists.

```rust
trait Rendezvous {
    async fn send(&self, to: NodeId, msg: Bytes) -> Result<()>;
    async fn recv(&self) -> Result<(NodeId, Bytes)>;
}
```

The library uses it to exchange public keys on first contact, address records, STUN mappings and punch timing. A message is small (under 4 KiB) and may be delayed by seconds. letify-link defines the **address record** in one documented binary format, so an implementation only transports it. The record holds the node id, a record version, a timestamp, a list of TCP candidates (`ip:port`), a list of UDP candidates, the NAT type of [NAT traversal](#link-nat), and optionally the address of a relay, and an ed25519 signature by the node key over all other fields. The signature is required, because not every Rendezvous signs. A transport that already signs, such as a pkarr signed packet, carries it anyway. The binary record is 113 bytes plus 6 bytes per IPv4 candidate, 18 bytes per IPv6 candidate and 1 + the length of each transport identifier. The layout is documented in `record.rs`: a flags byte (format version 2, relay present), the 32-byte node id, a 4-byte record version, a 4-byte timestamp in unix seconds, the NAT type with its port step, four candidate counts (TCP IPv4, TCP IPv6, UDP IPv4, UDP IPv6), the candidates, the optional relay, the transports (a count byte, then each as a length byte and its ASCII bytes), and the 64-byte signature over the domain prefix `letify-link record v2` and every earlier byte. A receiver refuses a record whose signature fails, that is more than 10 minutes old, or that is dated more than 60 seconds ahead of its own clock, and keeps the record with the highest record version. `RecordCache` does the keeping: per node id it holds the newest record seen, by record version and then by timestamp, and `RecordCache::accept` refuses an older one with `RecordError::Stale`, so a replayed old record cannot roll a node's addresses back. The cache holds at most 4096 nodes and drops the entry with the oldest timestamp when it is full. `rendezvous::recv_checked` is `recv_message` that passes every `Record` through a cache and fails with `InvalidData` on a record the cache refuses.

**Candidate cap and priority.** A record holds at most 8 TCP and 8 UDP candidates (`MAX_CANDIDATES`), and a decoder refuses a record with more. When a node knows more addresses than that, `record::prioritize` orders them and the node keeps the first 8, by this rule: the most recently verified first (an address that carried traffic or answered a probe, by its unix time; one never verified last), then a public address before a private one (loopback, link-local, RFC 1918, carrier-grade NAT 100.64.0.0/10 and IPv6 unique-local count as private), then IPv4 before IPv6, then the order the caller gave. `encode` keeps the first 8 of each list it is given and does not reorder.

**Transports.** The `transports` field lists the short ASCII identifiers (1 to 32 bytes of printable characters, at most 4, in the style of an ALPN identifier such as `letify-link/1`) of the connection backends the node accepts, in its order of preference. A peer picks the first identifier it also speaks. That lets two backends run side by side during a migration, for example iroh and letify-link in Ember. A record with no transports means `letify-link/1` only.

**Size at the cap.** The largest record has 8 TCP and 8 UDP IPv6 candidates, a relay and 4 transports of 32 bytes, which is 113 + 288 + 19 + 132 = 552 bytes, under the 1000-byte payload of pkarr. `record::to_pkarr_txt` writes the signed record as unpadded base64url text, split into strings of at most 255 characters, for one DNS TXT record of a pkarr packet; at the cap that is 736 characters in 3 strings. `record::from_pkarr_txt` joins the strings back to the signed bytes, which `AddressRecord::decode` then verifies. The packet's own signature does not replace the record's.

The trait gives no secrecy guarantee: the session handshake authenticates every peer, and the messages carry no secret.

The library sends these message kinds over the trait, each as a kind byte followed by its fields. Kinds are append-only: a new kind takes the next byte, and a receiver that does not know a kind fails to decode it with `InvalidData`, so a sender uses a kind only with a peer built from a crate that has it. The message set has no version field.

- `Hello`: the sender's ed25519 public key and a flag that asks for the receiver's record. A receiver refuses a Hello whose key differs from the node id the transport reports.
- `Record`: an encoded address record.
- `PunchOffer` and `PunchAnswer`: the protocol (TCP or UDP), a 16-byte random token, the start time and the stop time in unix milliseconds, and the sender's public mapping of each punch socket. `PunchOfferExt` and `PunchAnswerExt` add the NAT type and the policing flag.
- `RelayOffer` (kind 7): "meet me at this relay under this token". The fields are a 16-byte pairing token, the 32-byte node id of the relay and the relay address as a length byte (1 to 255) and that many UTF-8 bytes (`host:port`). The sender then calls `RelayDialer::connect` with the receiver's node id and the token, as [Relay](#link-relay) item 15 says.
- `RelayAnswer` (kind 8): the 16-byte token of the offer and one status byte, 1 when the sender will connect to the relay and 0 when it declines. The answer is advisory, since the relay's pairing timeout ends a wait that no one joins, but it lets the offerer stop waiting at once.

A `PunchOffer` with no mappings is a punch with no sockets and nothing else. It is not a relay request, and a receiver must not treat it as one: the relay meeting has its own kind.

**Timing rule.** The initiator sets the start time to its clock plus a lead of 10 s (`DEFAULT_LEAD`) and the stop time to the start plus a window of 150 s (`DEFAULT_WINDOW`), the values of letify's Python TCP punch. The answer repeats the start time and reports the time at which the answerer stops. Both sides dial from the start time and stop at the earlier stop time, so neither spends a window the other has closed. The two clocks are assumed to agree within about a second. A responder that names its own start is described in [Sidecar interface](#link-sidecar), Offers.

letify implements the trait with its provider bootstraps (ssh, `colab exec`, the Kaggle API and the Drive mailbox), and these are its default rendezvous. The owner also operates a signalling service at `letify.darkpyonix.dev`, a Cloudflare Worker, which letify uses as an auxiliary rendezvous in three cases: reconnection and resumption after the client changed (a new network or a new machine), pairing of two runtimes under `host="distributed"` without the client, and nodes that have no bootstrap. The service carries only small messages, signed address records and punch timing, and never session data, so its cost is small. When the service is unreachable, letify uses the bootstrap. That changes only how addresses are exchanged, not the path that carries data, so it is not a fallback to a slower path. A relay never runs on the service: a Worker cannot accept UDP, and a relay is a node role as the [Relay](#link-relay) subsection says. Another program implements it with its own signalling. darkpyonix Ember, for example, would use a hub that publishes pkarr signed packets. The library holds no provider-specific code.

#### Rendezvous demultiplexer <!-- id: link-rendezvous-demux -->

> One Rendezvous shared by many concurrent punches: `Demux` routes each message to the queue of its sender.

A node with one identity has one `Rendezvous` and one receive cursor. A punch (`driver::punch`, `punch_session`) reads that cursor and discards every message whose sender is not its peer, so two punches over the same Rendezvous at once steal and discard each other's messages. `letify_link::rendezvous::Demux<R>` removes that: it owns the Rendezvous `R`, runs one pump task that calls `R::recv()` and files each `(from, bytes)` under `from`, and hands out one `PeerRendezvous` per peer. The driver API is unchanged: a `PeerRendezvous` is a `Rendezvous` and is passed as `rdv`.

1. **API.** `Demux::new(r: R) -> Demux<R>` (needs a running tokio runtime, spawns the pump). `Demux::peer(node) -> PeerRendezvous<R>` returns the handle of a node, for an initiator that knows whom it dials. `Demux::accept().await -> io::Result<(NodeId, PeerRendezvous<R>)>` waits for a sender that has no live handle and returns its handle, with every message already queued for it. `PeerRendezvous::send(to, msg)` passes straight to `R::send`, to any node. `PeerRendezvous::recv()` yields only the messages whose sender is the handle's node, in arrival order. Counters: `PeerRendezvous::dropped()`, `Demux::dropped()` (all handles and pending peers) and `Demux::refused()`.
2. **Bounded queues.** Each peer queue holds at most `PEER_QUEUE` (64) messages. A message that arrives at a full queue evicts the oldest message of that queue and adds 1 to the dropped counters, so one chatty sender loses only its own oldest messages and cannot grow memory or push out another peer. Messages are at most `MAX_MESSAGE` bytes, so a queue holds at most 256 KiB.
3. **Unclaimed peers.** A message from a sender with no live handle opens a pending peer holding its messages in a queue as in item 2. At most `MAX_PENDING_PEERS` (64) peers are pending; a message from a further new sender is discarded and counted in `refused()`, and messages from an already pending sender are still queued. A pending peer is removed `PENDING_TTL` (60 s, the signalling TTL) after its first message if nobody claimed it, and its messages are discarded. Expiry is checked when a message arrives and when `accept` or `peer` runs. `accept` returns pending peers oldest first. `peer(node)` for a node that is pending claims that pending peer with its messages, so `peer` and `accept` never both hand out the same pending peer.
4. **Handles.** `peer(node)` for a node that already has a live handle returns another handle on the same queue; the handles compete for its messages. A handle that is dropped discards the messages still queued for it, and when the last handle of a node is dropped the node has no live handle. The next message from that node is a new pending peer for `accept`, and a later `peer(node)` starts empty (plus what a pending peer holds). Messages are not kept for a dropped handle, so a device that retries after its first punch ended is accepted as a new peer.
5. **Pump errors.** An error of kind `BrokenPipe`, `NotConnected` or `UnexpectedEof` from `R::recv` means the Rendezvous is closed and ends the pump. Any other error is treated as transient: the pump waits 1 s, doubling to at most 30 s (`PUMP_RETRY_FIRST`, `PUMP_RETRY_MAX`), and calls `recv` again, and a recv that succeeds resets the wait. After `PUMP_MAX_RETRIES` (8) errors in a row the pump ends with the last error. When the pump ends, every `PeerRendezvous::recv` and `accept` first returns what is already queued, then fails with that error (same kind and message). Nothing is retried after that, and nothing falls back: the embedder builds a new `Demux`.
6. **Drop.** Dropping the `Demux` aborts the pump, which drops its reference to `R`. Handles keep `R` alive for `send`. A `recv` or `accept` after the drop returns what is queued, then fails with `BrokenPipe` ("the demux was dropped").
7. **Undecodable messages.** The pump routes raw bytes and does not decode them, so a message that fails `Message::decode` is delivered to the handle like any other and the driver skips it as it does today. Routing by sender trusts the sender reported by `R`, as the driver does; the session handshake authenticates the peer.

A server:

```rust
let demux = Demux::new(SignalRendezvous::new(url, identity.clone())?);
loop {
    let (peer, rdv) = demux.accept().await?;
    tokio::spawn(async move {
        let got = punch_session(&rdv, peer, Endpoint::Responder { acceptor }, &opts).await;
        // use got.session; rdv is dropped when the punch ends
    });
}
```

#### Signalling service <!-- id: link-signal -->

> A Worker with one mailbox per node id carries signed bootstrap lines to a machine that has no address, so the machine needs no ssh.

The service is the auxiliary rendezvous of [Rendezvous trait](#link-rendezvous). Its source is `letify-signal/` (TypeScript, Cloudflare Workers and Durable Objects), served at `https://letify.darkpyonix.dev`. It stores nothing but undelivered messages, for at most 60 s. Hypothesis: a `Bootstrap` carried over this mailbox moves the shim protocol and the punch exchange as well as `MailboxBootstrap` does. The experiment is the branch `feat/link-signal-bootstrap`.

1. **Endpoints.** All bodies are bytes or JSON, all replies are JSON, and every path carries the protocol version `v1`.

   | Request | Who signs | Meaning |
   |---|---|---|
   | `POST /send/<to>` | the sender | Put the body (at most 4096 bytes) in the mailbox of node `<to>`. Reply 202 `{"ok":true,"seq":<n>}` |
   | `GET /recv/<node>?after=<seq>&wait=<s>` | node `<node>` | Long poll. Delete the messages of `<node>` with a sequence number up to `after`, then reply when a message above `after` exists or after `wait` seconds (0 to 25, default 25). Reply 200 `{"messages":[{"seq","from","at","body"}],"cursor":<n>}`, where `body` is base64 and `at` is the unix second the service accepted it. `cursor` is the highest `seq` the mailbox has issued |
   | `GET /ws/<node>` | node `<node>` | WebSocket Hibernation. The service pushes `{"seq","from","at","body"}` as text frames and the client acknowledges with `{"ack":<seq>}`, which deletes up to `seq`. A standing wait uses this, see below |
   | `GET /health` | nobody | Reply `{"ok":true}`. Carries no state |

   **Which wait uses which endpoint.** A standing wait, such as the mailbox read of `letify agent serve`, uses `/ws/<node>`, and the short waits of a connect (a `SignalBootstrap` and the user side of pairing) use `/recv`, because a pending long poll keeps the Durable Object awake while a hibernated WebSocket does not, and one agent polling all day would use about 86,400 s of the roughly 104,000 s of awake time per day (13,000 GB-s at 128 MB) that the Cloudflare free plan allows. The Python client (`letify/transport/linkwebsocket.py`, standard library only) signs the upgrade request as a `GET /ws/<node>` with an empty body, acknowledges every message it has handled with `{"ack":<seq>}`, and keeps the highest `seq` it delivered so that the backlog the service sends again after a reconnect is not delivered twice. When the socket drops it reconnects after 1 s, doubled for each failure in a row up to 60 s, and it never falls back to continuous long polling. The Mailbox registers a Hibernation auto-response pair, the text `ping` answered by the text `pong`, which the runtime answers without waking a hibernated object. The client sends the text frame `ping` after 30 s without a frame and treats no frame within 10 s as a dropped socket. A text `pong` is liveness only and is never returned as a message.

   `<to>` and `<node>` are 64 lowercase hex characters. Sequence numbers count from 1 per mailbox and are never reused. Messages of one mailbox are delivered in sequence order, at least once: a message is deleted by an acknowledgement or by its TTL, never by being read, so a receiver that reconnects with the last `after` it had sees the rest again.

   **User-Agent.** Every request, the WebSocket handshake included, carries `User-Agent: letify/<version>`, as the section "User-Agent" requires. Cloudflare's Browser Integrity Check answers the Python default with 403 and error code 1010 before the request reaches the Worker.

   **Connections.** `SignalClient` keeps the HTTPS connections it opened and sends the next request on an idle one, so a connect pays the TCP and TLS set-up once and not once per request. A connection serves one request at a time: a long poll holds its connection until it returns, so a send made meanwhile takes another idle connection or opens one, and at most 4 idle connections are kept (`MAX_IDLE`). A connection is returned to the idle list only after its reply was read to the end and the service did not say `Connection: close`. A request that fails on a reused connection before any reply byte arrives (the service or a middlebox closed it while idle) is sent once more on a new connection, signed again with a new nonce, and a failure on a new connection is not retried. The client uses `http.client` from the standard library. When the environment names a proxy for the service's host, it sends through `urllib` with a new connection per request, because `http.client` does not use a proxy. The WebSocket of `/ws/<node>` is its own connection and is not part of this list. The error texts do not change.

2. **Signed requests.** Every request except `/health` carries four headers: `X-Letify-Node` (the signer, 64 lowercase hex), `X-Letify-Time` (unix seconds, decimal), `X-Letify-Nonce` (32 lowercase hex, 16 random bytes) and `X-Letify-Signature` (128 lowercase hex). The signature is ed25519 by the signer's node key over these bytes, the sidecar's `sign` with domain `letify-signal v1`:

   ```
   letify-signal v1\n<METHOD>\n<path and query as sent>\n<time>\n<nonce>\n<sha256 of the body, 64 hex>
   ```

   The body hash of a request with no body is the hash of zero bytes. The service refuses a request, with the reply code in brackets, when a header is missing or malformed (400 `bad_request`), when the signer is not a canonical node id (400 `bad_key`), when the signature does not verify (401 `bad_signature`), when the time is more than 60 s from the service clock in either direction (401 `stale`), when the same signer used the nonce in the last 120 s (401 `replay`), and, for `recv` and `ws`, when the signer is not the node in the path (403 `forbidden`). That last rule is the proof of the recipient's key: nobody can read a mailbox without the node's secret key. A request can be sent by anyone, and a send is accepted only from a signer the service can name, so every message in a mailbox has an authenticated `from` that the service stamped, not one the body claims.
3. **Keys.** The service accepts a node id only when it is the canonical encoding of an ed25519 point that has no small order and lies in the prime order subgroup, the rule of [Identity](#link-identity), and it verifies a signature only when the second half (S) is below the group order. Upper case hex, a `y` coordinate not below 2^255 - 19, a point with 8 times itself the identity, and a point outside the prime order subgroup are all `bad_key`. The Worker does these checks itself in `src/ed25519.ts` and then calls WebCrypto `crypto.subtle.verify("Ed25519")`.
4. **Limits.**

   | Limit | Value | Refusal |
   |---|---|---|
   | Message body | 4096 bytes | 413 `too_large`, before the body is read past the cap |
   | Time to live | 60 s from acceptance; an expired message is deleted by a Durable Object alarm and never delivered | |
   | Mailbox depth | 32 messages | 429 `mailbox_full` |
   | Requests per signer | 120 per minute, of which 30 may be sends | 429 `rate_limited` with `Retry-After` |
   | Requests per client IP | 240 per minute, counted before any signature is checked | 429 `rate_limited` with `Retry-After` |

   The counters are fixed windows of 60 s kept in a Durable Object per signer and per IP, and the nonces of a signer sit in the signer's object, so a nonce is refused on every replica. A long poll is one request. The limits are chosen from the traffic of one connect, about 20 messages in 10 s, and are settings of the Worker, not part of the wire protocol.
5. **Privacy.** The service logs the request method, the reply code, the length of the body and a coarse timestamp. It never logs a node id in full, an address, a header value, or any part of a body. A body is read only to store and deliver it.
6. **Trust model.** The service is untrusted for content. It can read, delay, drop, reorder and replay inside the TTL every message it carries, and the design assumes it does all of them. Therefore:
   - Every bootstrap line is wrapped in an **envelope** that the sending node signs and the receiving node verifies, and the service's `from` is not relied on. The envelope is one JSON object: `{"v":1,"from":"<64 hex>","to":"<64 hex>","sid":"<32 hex>","n":<int>,"t":<unix s>,"line":"<the line>","sig":"<128 hex>"}`. `sid` is drawn at random by the side that starts the bootstrap and copied by the other side, so a line of an old bootstrap is not a line of this one. `n` counts from 1 per sender and `sid`. The signature has domain `letify-signal line v1` and covers `from`, `to`, `sid`, `n`, `t` and `line`, each followed by a newline except `line`, which comes last.
   - A receiver drops, and counts, an envelope that is not valid JSON or has other fields, whose `from` is not the node it expects, whose `to` is not its own id, whose `sid` is not the bootstrap's, whose `n` is not above the highest seen for that `sid`, whose `t` is more than 60 s from its clock, or whose signature does not verify. It does not reply to one.
   - The service sees the lines. They hold node ids, candidate addresses, NAT types, the shim port and the letify version, and never a secret, a token or a key, so reading them gives an observer what the service already sees in the request addresses. Content is signed, not encrypted. The session that follows is the Noise session of [Session](#link-session).
   - **The receiving agent never executes a command that the line supplies.** The agent is the program on the address-less machine that listens on its mailbox. It accepts a config line only from a node in its own list of paired nodes. Of the config line it takes `version`, `wait_s` (clamped to 1 to 600) and `resume_s` (clamped to 1 to 3600) and nothing else: `binary`, `python`, `bootstrap`, `relay`, `worker_command`, `relay_command`, `allow` and `bind` are ignored if present, and a test pins it. The agent builds the shim configuration from its own configuration: the `letify-link` binary it was installed with, its own Python, the worker and relay programs of its own installed letify, `allow` set to the verified sender and `bind` set to its own. Of the lines after the config, it passes to the shim only `rendezvous`, `punch` and `handover`, with the node they name set to the verified sender, and answers `ping` itself; any other `op` is dropped. An attacker who holds the paired node's key can start a worker on the machine, which is what pairing grants, and no one else can start anything.
7. **No sources in the config line.** The 4 KiB cap leaves no room for `linkchannel.bootstrap_source` and `relay_program()`, and the agent must not run what it is sent. A signalled bootstrap therefore sends this config line and no more: `{"op":"config","version":"<letify version>","wait_s":<int>,"resume_s":<int>}`. `SignalBootstrap` reduces the config line `connect_over` writes to this one. The agent runs the worker and relay programs of its own installed letify. The `ready` line the agent forwards carries `version`, the agent's letify version. The two sides refuse to go on when the versions differ: the agent answers the config line with `{"event":"error","error":"letify version mismatch: client <a>, agent <b>"}`, and the local side turns a `ready` line whose `version` differs from its own into the same error. The reason reaches the user in the connect failure, as every infrastructure failure of [Sidecar interface](#link-sidecar) does.
8. **Failure.** A service that does not answer, answers with a code above, or whose mailbox the agent never reads fails the bootstrap with the reason: `the signalling service ...`, or `the agent <node> did not answer in <s> s`. `SignalBootstrap.start` sends three `ping` lines before the shim config. The first only warms the connections, because it pays the TCP and TLS set-up of the send and the poll connection once, and its time is discarded. The larger of the round trips of the other two becomes `rtt_s` and so the lead of the punch, as for `MailboxBootstrap`. A ping that is not answered in `ping_timeout_s` fails the bootstrap, the first one included. No mailbox failure falls back to another bootstrap: the account's own order of bootstraps decides, as the [Rendezvous trait](#link-rendezvous) says.
9. **Rust client.** The `signal` feature of letify-link (`letify_link::signal`, forwarded by the letify crate as `signal`) adds `SignalRendezvous`, a [`Rendezvous`](#link-rendezvous) over this service, so an embedder needs no client of its own. `SignalRendezvous::new(base_url, identity)` takes the service URL (`DEFAULT_URL` is `https://letify.darkpyonix.dev`) and the node `Identity`, and `.user_agent(text)` sets the User-Agent, which defaults to `letify-link/<crate version>` (an embedder names itself, for example `ember/1.0`; the default library agents of an HTTP stack are blocked as item 1 says). It speaks HTTP/1.1 over rustls with the ring backend and the Mozilla trust roots of `webpki-roots`, on tokio, and reuses one idle connection between requests, retrying once on a new connection when a reused one fails before any reply byte. An unusable URL (not `http` or `https`, or with a path) fails the first request with `InvalidInput`. The feature adds `tokio-rustls`, `webpki-roots`, `sha2` and `base64` and nothing else to the build; the default build gains none of them.
   - **Endpoints.** `send(to, msg)` is `POST /send/<to>`, and `recv()` is a loop of `GET /recv/<own id>?after=<cursor>&wait=25`. It does not use `/ws`: a WebSocket needs a framing and handshake implementation that no crate in the lock provides, and an embedder that waits all day on a mailbox is not the case that item 1 reserves `/ws` for.
   - **Signing.** Each request carries the four headers of item 2. The signature covers `letify-signal v1\n<METHOD>\n<path and query as sent>\n<time>\n<nonce>\n<sha256 hex of the body>`, byte for byte as the Python client signs it, and the nonce is 16 random bytes as 32 lowercase hex.
   - **Messages.** A `Rendezvous` message is the body as it is, with no envelope: the `from` the service stamps is the sender, which the trait reports as the `NodeId`. A message over `MAX_MESSAGE` (4096 bytes) fails `send` with `InvalidInput` before any request.
   - **Cursor and duplicates.** The client keeps the highest `seq` it has returned. Its next `recv` request sends that as `after`, which also acknowledges everything up to it, and a message with a `seq` at or below it is dropped. Messages of one reply are returned one by one in `seq` order. A reply whose `from` is not a valid node id is skipped.
   - **Errors.** A status of 400 or above fails with `io::Error` whose text is `the signalling service refused the request: <code> (HTTP <status>)`, with `, retry in <s> s)` when the reply carries `Retry-After` (kind `WouldBlock` for 429, `InvalidData` for 413, `PermissionDenied` for 401 and 403, `Other` otherwise). A connection, TLS or timeout failure fails with `the signalling service did not answer: <reason>`. `recv` does not retry on its own; the caller decides, as the trait leaves it.

#### Agent and pairing <!-- id: link-agent -->

> A persistent agent reached through the signalling service serves the nodes paired with it, so an address-less machine needs no ssh server.

Hypothesis: one long-running process holding a list of paired node ids carries a machine with no address. The experiment is the branch `feat/link-agent-pairing`. An account that names an agent is written by the login of item 8, and the connect that uses it is item 11. The experiment of item 11 is the branch `feat/link-signal-live`.

1. **Identity and state.** The agent keeps its state in `~/.letify/agent/` (under `LETIFY_HOME` when that is set), created with mode 0700. `link.key` is the agent's node key, the 64 hex character file of the sidecar, created by the sidecar with mode 0600 on first run and refused when group or others can read it, as [Relay](#link-relay) item 14 says. `paired.json` is `{"nodes":{"<node id>":{"label":"<text>","at":<unix s>}}}`, written by a temporary file and a rename with mode 0600. The label is at most 64 printable characters. The agent re-reads the file when its modification time changes, so `letify agent unpair` takes effect in a running agent within one poll, at the latest 5 s later (`POLL_S`, the wait of one poll).
2. **Token v2.** `letify agent serve` prints one line to give to the user side: the prefix `letify-agent2:` followed by URL-safe base64, without padding, of this JSON: `{"v":2,"agent":"<agent node id>","secret":"<64 hex, 32 random bytes>","signal":"<URL>","version":"<letify version>","exp":<unix s>}`. A token that does not start with the prefix is refused by name: when it decodes as a Tailcat token the error says it is a Tailcat token from `letify client shell connect` and that this login needs the one `letify agent serve` prints. The secret lives in the memory of the running agent only, so a restart invalidates every token it printed. The secret expires 15 minutes after it was made (`exp`) and works once. After 5 wrong proofs it is discarded. Each run prints a new token, and the paired list outlives the run.
3. **Pairing.** The user side sends one envelope (Signalling service item 6) with a fresh `sid`, `n` 1 and the line `{"op":"pair","proof":"<64 hex>","label":"<text>"}`. The proof is `HMAC-SHA256(secret, "letify-agent pair v1\n" + user node id + "\n" + agent node id)` as hex, so the secret itself never leaves the user's machine, and the proof names both nodes, so a proof cannot be moved to another agent. The agent opens the envelope as it does every other, compares the proof in constant time with each live secret, and on a match discards that secret, records the sender in `paired.json` and answers with a signed envelope of the same `sid`, `n` 1, with the line `{"event":"paired","agent":"<agent node id>","version":"<letify version>"}`. When no secret matches it answers `{"event":"pair_refused","error":"the pairing secret is wrong, used or expired"}`, one text for all three reasons, and only while fewer than 5 refusals were sent to that node in the last 15 minutes. An envelope the agent has already taken (same sender, `sid` and `n`) is dropped, and a replay of a successful pairing after the secret is discarded gets `pair_refused`. The user side that receives `paired` from the agent node it expects stores the agent node id and the signal URL in the account, and on `pair_refused` or no answer in 30 s fails the login with that reason.
4. **Who is served.** A message from a node that is not in the paired list, and is not a valid `pair`, starts nothing and gets no answer. For each paired sender the agent keeps at most one conversation, a `SignalAgent` of Signalling service item 9 with `paired` set to that sender, so the shim runs with `allow` set to the sender and the rules of Signalling service item 6 hold unchanged. A message of a paired sender with a new `sid` starts a new conversation and ends the previous one, unless that one has handed over to a running worker, which is left to finish. A `sid` the agent has already seen is never started again. The agent runs at most 4 conversations with a running shim at once (`--max-conversations`); a paired node over the cap gets `{"event":"error","error":"the agent is busy: <n> conversations"}`.
5. **The loop.** `letify agent serve` reads the mailbox over the WebSocket of Signalling service item 1 (`SignalClient.watch`) and dispatches each message. A failed read or connect is retried after 1 s, doubled for each failure in a row up to 60 s, and the first failure and the recovery each print one log line. SIGTERM and SIGINT stop the loop, end every conversation that has not handed over and exit 0. The agent writes one log line per event to standard error: `paired <12 hex of node> (<label>)`, `refused pairing from <12 hex>`, `conversation <12 hex> started`, `conversation <12 hex> ended`, `unpaired <12 hex>`. A line never holds a secret, a proof or a token, and a node id is cut to 12 characters.
6. **Unpair.** `letify agent unpair <node>` removes the node from `paired.json`, where `<node>` is the full id or a unique prefix of at least 8 characters, and `letify agent paired` lists the nodes with label and time. A running agent that sees the change ends that node's conversation, killing its shim even after hand-over, and answers its later messages with nothing.
7. **The URL.** The service URL is, in order: `--signal`, the environment variable `LETIFY_SIGNAL_URL`, `signal` in `~/.letify/agent/config.toml`, then `https://letify.darkpyonix.dev`. The token carries the URL the agent used, and the user side uses the token's URL, so the two sides cannot disagree. A plain `http://` URL is accepted only for a loopback host.
8. **Login.** `letify login tunnel <alias> --connect <token>` dispatches on the prefix of the token: `letify-agent2:` takes this path, anything else is refused, and a Tailcat token is refused by name with the migration. This path needs no ssh. It makes the account's node key `~/.letify/accounts/<alias>/link.key` (the key `connect_over` uses for the same account), pairs as item 3 says and writes `kind = "tunnel"`, `agent = "<agent node id>"` and `signal = "<URL>"`. A token past its `exp` is refused before anything is sent.
9. **Commands.** `letify agent` runs on the address-less machine and builds no Launcher, because the machine has no accounts. `letify agent serve` is the only tunnel setup.
10. **Dependencies.** The agent is the standard library and the `letify-link` binary. It adds no package.
11. **Connect.** A `tunnel` account with an `agent` field is reached through the agent, with no ssh. The account is a letify-link account without a `link` option: `link = "ssh"` on it is refused by name, because there is no ssh server to reach. It has no address, so `Tunnel.address` is `None` and no strategy is raced. `Tunnel.link()` returns the session's measurements with no ssh command, as `Colab.link()` does. `connect_link` calls `linkchannel.connect_signal`, which opens the sidecar of the account's `link.key`, builds a `SignalClient` for the account's `signal` URL and a `SignalBootstrap` for the node `agent`, and calls `connect_over` with no address, `punch=True`, the channel named `the signalling service` and no binary preparation, because the agent holds the binary of its own machine. The ping of `SignalBootstrap.start` is the bootstrap round trip, so `lead_ms` and the shim wait follow the rules of [Sidecar interface](#link-sidecar) item 8. A failure raises `ProviderUnavailable` with the reason and falls back to nothing.
12. **The ssh target.** `letify agent serve --ssh-target HOST:PORT`, or `ssh_target` in `~/.letify/agent/config.toml`, sets the sshd that the ssh stream of [Sidecar interface](#link-sidecar) item 11 reaches on this machine. It defaults to `127.0.0.1:22`. The agent has no ssh server of its own, so the stream is useful only on a machine that runs one; without one the stream is closed and nothing else is affected.
13. **What needed ssh.** Every step of a login that used ssh has a session equivalent on an agent account: the workspace check and the device query of `letify login tunnel` run over the `exec` stream (Tunnel login section), `letify login tunnel <alias> --detect-devices` asks an agent account again over the same stream and then follows [Recording devices at login](#login-records-devices) item 7, and `Tunnel.check`, the device listing and the worker listing already run over it. There is no key install or key confirmation, because the session authenticates with node keys. An agent account's `--detect-devices` is no longer refused for having no address.
14. **Tailcat fields.** A `tunnel` account that names `tailcat` or `tailcat_port` is refused when its provider is built, as [Connection strategies](#connection-strategies) says: the error names the account and the field, says Tailcat was removed in 3.0 and gives the migration, `letify agent serve` on the machine and then `letify login tunnel <alias> --connect letify-agent2:<token>`. The same fields on any other account kind are refused with the obsolete-since-3.0 text and no agent migration. `tailcat_binary` on any kind is ignored with a one-line notice.

#### NAT traversal <!-- id: link-nat -->

> The library classifies the NAT, predicts ports, sprays where prediction fails, and detects a network that drops a punched flow after it opens.

1. **NAT type.** The node asks several address observers (at least 3) for its mapping, one after another from the same UDP socket, and compares the results. An **address observer** is anything that reports the public address it sees a UDP datagram come from, and is the trait `AddressObserver` (item 6 below). The STUN servers below are observers, and so is a QAD responder. Asking one after another matters: concurrent requests take consecutive ports in an order nobody controls and hide the step. The default servers are `stun.nextcloud.com:443`, the server letify's TCP punch already uses, `stun.l.google.com:19302` and `stun.cloudflare.com:3478`. Fewer than 3 answers is an error, not a guess. The same mapped port from every server means an endpoint-independent mapping. A port that differs per server means a symmetric NAT, and the node reports the step, the median difference between consecutive ports, where 0 means no pattern. Types are reported to the peer through the rendezvous.
2. **Port prediction.** When one side is symmetric and the other is not, the symmetric side's next mapped ports are predicted from the observed step, and the other side sends to a small window of them: the last mapped port plus the step times 1 to 16 (`PREDICT_WINDOW`), stopping at the ends of the range 1024 to 65535. A step of 0 predicts nothing.
3. **Many-port attempts.** When both sides are symmetric, or prediction fails, each side opens up to 256 ports and sends to up to 256 destination ports (the birthday attempt). The limit is a library setting (`BIRTHDAY_PORTS`) and a UDP punch sends at most 500 datagrams a second in total (`SPRAY_PER_SECOND`), cycling through the socket and destination pairs. With 256 mappings on one side and 256 random destinations on the other, one hit has a probability of about 0.64.
4. **Policing detection.** After a path is established, the library sends a bulk burst on it before declaring it usable. A path that answers 30 round trips and then delivers under a twentieth of the floor, as [Link floor](#link-floor) describes, is reported as `policed` with the measured rates. The caller then rejects it as a failure. The check is `policing::check` on the client and `policing::serve` on the peer, run on the subflow before the session handshake. It runs 30 round trips, then a bulk burst up and a bulk burst down of 1 s each, in frames of 16 KiB with at most 64 KiB unacknowledged, so a throttled path is measured within a bounded wait. Each rate is the bytes delivered divided by the time until the peer confirmed the end. A direction under a twentieth of the floor gives `Policed`. A stream reported as policed is not reused.

A UDP punch succeeds on the first acknowledgement of its probe and then sends two more, so the peer sees one too. That shows the path works in both directions at that moment, and the session handshake over it is the proof. A punch yields at most one UDP path, however many sockets probe: `udp: N` is the number of probing sockets, which raises the chance that one pair of them gets through, and it is not a number of paths. The two sides do not choose the pair alike. The initiator alone chooses it, as its first acknowledged socket and peer address, and opens the QUIC connection from it. The responder keeps all its probing sockets listening for a QUIC handshake, as the TCP responder keeps the connection on which the hello arrives, keeps the socket and the source address of the first handshake that completes, and closes the rest. It waits no longer than the punch window plus the QUIC connect time (10 s).
5. **No Tailcat.** The UDP address exchange moves to the Rendezvous trait and the STUN step above. letify has no Tailcat: `letify setup tailcat`, `letify client shell connect` and the Tunnel account's `tailcat` and `tailcat_port` fields do not exist, and an account that names them is refused ([Connection strategies](#connection-strategies)). A Tunnel account names an agent.
6. **Address observers.** `AddressObserver` is an object safe async trait: `observe(&self, socket) -> io::Result<Mapping>` sends from the given UDP socket and returns the observer's address with the public address it saw. `classify_with` takes a list of observers in the order to ask, and `classify` is `classify_with` over `StunObserver`s. The crate provides two implementations. `StunObserver` speaks RFC 5389 Binding to one STUN server. `QadResponder` and `QadObserver` are a smaller exchange for a node that wants to be an observer without a STUN server, such as Ember's main server (the name is after QUIC address discovery, which they imitate over a plain UDP datagram). A QAD request is the 4 bytes `LQAD`, the version byte 1, a 16-byte random nonce, padded with zeros to 128 bytes so a reply is never larger than its request. The reply is `LQAD`, the version byte, the nonce, the family byte (4 or 6), the observed port (2 bytes big endian), the observed IP (4 or 16 bytes) and an ed25519 signature by the responder's node key over the domain prefix `letify-link qad v1`, the nonce and every byte before the signature. An observer built with the responder's node id accepts a reply only when the nonce matches and the signature verifies under that id, so an attacker who cannot sign cannot move the mapping; an observer built without a node id checks the nonce only. The responder answers from the socket that received the request. Signing costs the responder more than the datagram costs the sender, so it spends tokens first: a bucket for all sources (`QadLimits::global_per_s` 2000 a second, burst 2000) and a bucket per source IP address (`source_per_s` 10 a second, burst 20; `source_burst` caps it, and a table of at most 4096 addresses is kept, the least recently seen dropped). A request that finds either bucket empty is dropped with no reply. `QadResponder::with_limits` sets other values. In-process observers that implement the trait stand in for STUN in tests.
   - **TCP dial-back.** A QAD request can ask the responder to test whether a TCP port of the requester is reachable from outside, so a host with a public IP address publishes its guessed TCP candidate only when it is. The request keeps its 128 bytes and version byte 1. Request byte 21 (the first byte after the nonce) is the flags byte and bit 0 asks for a dial-back, bytes 22 and 23 are the TCP port to test, big endian, and the rest stays zero. A request names a port and no address, and any other byte is ignored, so the responder cannot be pointed at a third party.
   - **Dial.** The responder makes exactly one TCP connect, with a 1 s timeout, to the observed source IP of the request datagram and the given port. The connection is closed at once without a byte written. Port 0 is not tested. The responder spawns the connect, so the receive loop never waits for it.
   - **Reply.** A reply to a request with the dial-back bit carries one more byte after the observed IP, before the signature: 0 not reachable, 1 reachable, 2 not tested. The signature covers it. A reply to a request without the bit is the old layout, byte for byte. The client reads the reply by length, so the old layout means not tested. A responder from before this item ignores the flag bytes as padding and answers in the old layout, so an old responder yields not tested, never an error. The reply is at most 105 bytes, under the 128 of the request.
   - **Cost.** A dial-back request spends the usual token from the source bucket and the global bucket, and `QadLimits::dialback_cost` more from the source bucket (default 4, so 5 in all). When the source bucket lacks them, or `QadLimits::dialback_concurrent` connects (default 32) are already running, the responder answers the address without testing and the reply says not tested. A request that cannot pay the usual token is dropped as before. The source IP of a UDP datagram can be forged, so a forger can make the responder send a SYN to a victim IP at a chosen port. The cost, the per source and global buckets and the concurrency cap bound that to at most 32 connect attempts in flight and 2 a second per forged source address, with no amplification, because the connection carries no data and the responder never reports the result to anyone but the observed source.
   - **Client.** `QadObserver::observe_tcp(socket, port) -> io::Result<(Mapping, Reachability)>` sends the flagged request. `Reachability` is `Reachable`, `Unreachable` or `NotTested`. `observe` is unchanged and returns the mapping alone. The crate's own TCP candidates come from the sidecar, which observes with STUN and so cannot ask for a dial-back, so it does not use this call. `plan::tcp_mappings` is unchanged, and an embedder with a public IP host calls `observe_tcp` for its listener port and offers the candidate only for `Reachable`.
   - **Tests.** `a_dial_back_to_a_listening_port_is_reachable`, `a_dial_back_to_a_closed_port_is_not_reachable`, `the_responder_dials_only_the_observed_source_address`, `a_dial_back_is_charged_more_than_a_plain_request`, `a_dial_back_over_the_concurrency_cap_is_not_tested`, `an_old_format_request_still_gets_the_old_format_reply`, `a_reply_without_the_reachable_byte_reads_as_not_tested`.
7. **Port sharing by platform.** A TCP punch binds the listener, the connecting socket and the STUN socket to one local port (`punch::reusable_socket`). On Unix the sockets set `SO_REUSEADDR` and, where the platform has it (every Unix but Solaris and illumos), `SO_REUSEPORT`. Windows has no `SO_REUSEPORT`, and its `SO_REUSEADDR` already lets several sockets bind one address and port, so on Windows the sockets set `SO_REUSEADDR` only and leave `SO_EXCLUSIVEADDRUSE` off (its default); setting it would refuse the second bind. Two Windows caveats follow. First, which socket receives a crossing SYN is not specified when a listener and a connecting socket share a port: the simultaneous open may complete on the connecting socket or as a connection accepted by the listener. The punch takes whichever completes first and agrees on the connection with the hello of [Session](#link-session) as on Unix, so either outcome works, but a Windows punch may take one more attempt than a Unix one. Second, another process that binds the same port with `SO_REUSEADDR` can take segments meant for the punch, so the punch binds an ephemeral port chosen by the system and not a fixed one. Third, Windows fails a UDP receive with `ConnectionReset` after the socket sent a datagram to a closed port, so the UDP punch ignores that error and keeps receiving. Fourth, Windows holds a TCP dial to a closed port for seconds instead of refusing it at once, so a TCP punch whose window closes during a dial reports it as `N x still dialing` in place of a refusal.

8. **A punch explains itself.** The initiator's `punch` reply, and the error of a `punch` that fails, carry a one-line report: `here: NAT <type>, offered tcp <N> (<P> predicted) udp <M>; there: NAT <type>, offered tcp <N> udp <M>; udp plan: <S> socket(s) to <D> destination(s) (fixed|fixed, <P> predicted|birthday)`. `<type>` is `endpoint_independent`, `symmetric:<step>` or `unknown`; `predicted` counts the offered TCP mappings that are a predicted port and not the bound one. `there` is `no answer` when the peer never answered, and the plan part is left out when the failure came before the exchange. A failure caused by classification names the count: `cannot classify the NAT: 2 of 3 address observers answered, 3 are needed to classify the NAT`. The error reply of `punch` also holds `detail`, an object with `nat` and `peer_nat` (`null` when unknown, with `nat_error` holding the reason) and the same `report`, so a caller can print it without parsing the message. `unknown` is only a type that was not asked for: with `public_ip` and no `observers` both sides are `unknown`, offer their bound ports, and the plan probes the peer's mappings alone. A classified side is never reported as `unknown`. When one side is classified `symmetric` and the other `endpoint_independent`, item 2 applies, and when both are `symmetric` with step 0, item 3 applies; neither depends on the other side being known. When a punched UDP path fails its QUIC connect while other paths survive, the reply's `report` ends with `; udp: did not open: <reason>`, so a lost UDP path is visible beside the TCP paths that carried on.

#### Relay <!-- id: link-relay -->

> A relay is a role any node can take. letify runs none and uses only a relay the user registers.

The library can forward frames through a third node when no direct path exists. It is the Cargo feature `relay`, and the sidecar letify builds includes it. The relay protocol is not wire compatible with iroh-relay: a node dials the relay, and the relay forwards session ciphertext between two node ids that have authenticated with it. The session keys are end to end, so a relay sees only ciphertext. Public address discovery does not need a relay. It uses STUN, as [NAT traversal](#link-nat) says.

1. **A role, not a product.** Any node running letify-link can offer to relay for the peers that have authenticated with it. A dedicated relay server is the same code run as a standalone node with `letify-link relay`. There is no separate server product, and letify operates no service.
2. **Star topology.** A fixed, managed hub node that every device punches to can forward between two devices that cannot reach each other directly. Ember's main server is the intended hub.
3. **Registration.** A relay is used only when the user names it in `~/.letify/config.toml` in a top-level array of tables, one per relay: `[[relays]]` with `address = "relay.example.org:443"` and `key = "<node id>"`. The key is the relay's node id, and the session uses it to authenticate the relay. With none registered, letify behaves as if relays did not exist: a pair that cannot connect directly fails with its reason.
4. **No other relay.** letify never falls back to a relay the user did not register, and never to a public relay.
5. **Same policy as any path.** A relayed path is held to [Link floor](#link-floor) and the 25% rule like every other path, so a slow relayed path is rejected as a failure. A relay's throughput is bounded by the link of the node that relays.
6. **Promotion.** While a session runs over a relayed path, the path manager keeps trying direct paths. A direct path that carries acknowledged traffic replaces the relayed one at once, with no dwell, no confirmation and no 25% threshold, as [Paths and the path manager](#link-paths) says under Relay is the last resort, and the relayed path then closes.
7. **Relay handshake.** A node connects to the relay over TCP and runs the Noise IK handshake of [Session](#link-session) with the relay's node id as the responder key. The relay learns the node id of the client from it and applies its policy: an allow list of node ids, or open (any node that completes the handshake). A node the policy refuses, or a connection that does not complete the handshake within the handshake timeout, is closed with no reply. The handshake keys protect only the request and the reply below. **Pre-auth limits.** Before the request has been read a connection is unauthenticated, and on an open relay a node id costs nothing, so no per-node limit bounds it. The relay holds such connections to a budget of its own, separate from `max_connections`: `max_preauth` at once (default 64), `max_preauth_per_ip` from one source address (default 4), and `handshake_timeout` for the handshake and the request together (default 4 s). A connection over either count is closed at accept with no reply. The budget is released when the request has been read. The pairs that wait for a counterpart are capped as a whole by `max_waiting` (default 4096), on top of `max_pending` for one node; a request over the cap gets status 1.
8. **Pairing request.** After the handshake the client sends one record: a 2 byte length and the Noise transport ciphertext of 48 bytes, the node id of the peer it wants (32) and a pairing token (16, random, chosen by the application and shared with the peer through the rendezvous). The relay answers with one record of the same form whose plaintext is a status byte, 0 for paired, 1 for refused, followed by a short English reason when refused.
9. **Pairing.** Two requests pair when each names the other's node id and both carry the same token. The first request waits, for at most the pair timeout (30 s default), for the second. A timeout, a client with more than `max_pending` waiting requests or a duplicate waiting request gets status 1. `max_pending` is a `RelayConfig` setting whose default is 64, sized for a hub that serves many devices; an operator of a small relay lowers it. Both clients receive status 0 at the moment of pairing.
10. **Splice.** After status 0 the relay copies bytes between the two connections in both directions without reading them. What the clients write next is the end-to-end session handshake and its records, so the relay sees only ciphertext, the node ids, the token, sizes and timing. The spliced connection is an ordinary subflow transport: the initiator of the session calls `Session::connect` on it and the responder `Acceptor::accept`. When either side closes or fails, the relay closes the other.
11. **Limits.** Each direction of a pair uses one buffer of 16 KiB (`buffer_bytes`), so a pair holds at most 32 KiB in the relay and a slow reader slows its writer by back pressure. The relay limits the bytes it forwards from each client to `rate_limit` bytes per second (default none) by delaying reads. The limit is a budget for the client and is shared per pair: each live pair of the client gets `rate_limit / n` bytes per second in the direction the client writes, where `n` is the number of live pairs of that client at that moment, so a client with one pair gets the whole budget and a device with many pairs cannot take the share of another through the hub. `pair_rate_limit` (default none) caps one pair at a fixed rate in the same direction, and a pair is held to the smaller of the two. The share is by live pair, idle or not. The limits are set by the operator and are not negotiated.
12. **Dialing.** `RelayDialer` holds the relay address, the relay node id and the client identity. `connect(peer, token)` returns the transport after status 0, and `candidate(name, peer, token)` wraps it as a path manager candidate of the Relay kind. Both peers call it with the same token. A relayed candidate is named by the caller, for example `relay:<host>`.
13. **Allow-list updates and revocation.** The allow list of a running relay can change. `Relay::allow(node)` admits a node id from then on, and `Relay::revoke(node)` removes it: the relay refuses its new handshakes, drops its waiting requests and closes every live splice that has the node on either end at once, which closes the other end of each splice as item 10 says. The relay has no heartbeat, so "at once" means the splice ends within one scheduling step of the call and not at the next keepalive. `revoke` overrides the startup policy, so a node an open relay admitted is refused after a revoke until `allow` is called for it. `Relay::handle()` returns a cloneable `RelayHandle` with the same two calls, because `Relay::run` consumes the relay.
14. **Run mode.** `letify-link relay --listen ADDR --key PATH [--allow NODEID ...] [--rate-limit BYTES_PER_SECOND]` runs a relay. The key file holds the 32 byte node secret as 64 hex characters; the command creates it with mode 0600 when it is missing and prints the node id on the first line of standard output. Without `--allow` the relay is open. Without the Cargo feature `relay` the command exits with an error that says so. On Unix, loading an existing key file for the sidecar or the relay fails when the file is readable or writable by group or others (mode bits 0077) or is not owned by the user running the command; the error names the file and says to run `chmod 600`.
15. **Meeting at a relay.** The offerer sends `RelayOffer` through the rendezvous and calls `RelayDialer::connect(peer, token)`. The answerer runs `RelayPairing`: for each `RelayOffer` it asks the caller's `trust` function whether to use that sender, relay node id and address, because an offer names an address to dial and an unchecked one would let any rendezvous sender make the node connect anywhere. When the function says yes the answerer sends `RelayAnswer` with status 1, calls `RelayDialer::connect(sender, token)` with its own identity, and passes the transport to `Acceptor::accept`, which returns the new session to the caller. When it says no the answerer sends status 0 and dials nothing. `RelayPairing::handle` serves one offer, for an embedder that runs its own receive loop; `RelayPairing::run` is the standing loop over a rendezvous that carries only these messages, and ignores every other message. Both are in the Cargo feature `relay`.

#### Identity <!-- id: link-identity -->

> Nodes are ed25519 keys. The Noise static key is derived from the node key.

A node holds an ed25519 key pair. Its node id is the public key. The X25519 static key used by the handshake is derived from the ed25519 key by the standard conversion, so one identity serves both signatures and the handshake. The handshake proves the node id by the check of [Session](#link-session) item 1: the responder compares the Montgomery form of the claimed ed25519 node id with the static key that authenticated. letify keeps its node key in `~/.letify/accounts` and never in a tracked file. The remote key lives for one session.

**Valid node ids.** A node id is valid when it is the canonical 32 byte encoding of an ed25519 point that is not of small order and is free of torsion. `NodeId::try_from_bytes` and `FromStr` refuse any other id, and so do signature checks, the Montgomery conversion of the handshake, the relay and every policy lookup. Signatures are checked with the strict verification of ed25519 (`verify_strict`). The points A and -A, which differ only in the sign bit of the last byte, convert to the same X25519 key, so they are two encodings of one key. `Session::peer()` returns the **canonical** id of the other side, so a value taken from it and stored, compared or passed to `Acceptor::revoke` or `PeerPolicy::allow` is the same for both encodings of a key. `Session::peer_presented()` returns the id exactly as the handshake carried it, which can be the sign-flipped alias. The sidecar protocol reports the presented id, because the Python package keys on the id it was given. The acceptor compares canonical ids in `revoke`, in the allow check of a join and in every policy lookup, and a resumed session is checked against the same policy, so an alias never bypasses either. Every allow, revoke and policy lookup is keyed on the **canonical** id, the encoding with that sign bit cleared (`NodeId::canonical`), so a revoked node stays revoked under its other encoding, and `PeerPolicy::allow` admits both encodings of a listed node. A callback given to `PeerPolicy::from_fn` receives the id as presented, after the revoked set has been checked on the canonical id.

The embedding application may supply its own ed25519 secret key, and the library derives the Noise static key from it. Ember, for example, registers a device by an iroh NodeId, which is an ed25519 public key. letify generates its own key and supplies none.

The session resumption of Session item 5 also serves a client whose process was suspended, as a phone app is: keys are kept, and the streams resume after the path manager reconnects or fail with a connection error when the resume window ends. Nothing in the library may require a desktop operating system, so iOS and Android clients are not precluded. Browsers are out of scope.

The library does not assume a topology. A star of one server and about 10 nodes and clients per account, with long-lived connections and many streams, is the intended case for Ember. It requires only the Rendezvous trait, node ids and the relay role of [Relay](#link-relay), and letify does not depend on it.

#### Punch driver <!-- id: link-punch-driver -->

> One public call runs a whole hole punch over a `Rendezvous` and returns an established `Session`; the sidecar's `punch` operation is built on the same driver.

The driver is the module `letify_link::driver`. An embedder that supplies its own `Rendezvous` calls it and does not reimplement the offer, answer and timing of [NAT traversal](#link-nat).

1. **Entry points.** `driver::punch_session(rdv, peer, endpoint, &options)` runs the punch and returns `PunchedSession { session, info }`. `driver::punch(rdv, peer, role, &options)` stops after the sockets are punched and returns `Punched`, for a caller that wants the paths and not a session. `rdv` is `&R` for any `R: Rendezvous`; `Rendezvous` is not object safe, so the driver is generic over it. `peer` is the other side's `NodeId`.
2. **Roles.** `Endpoint::Initiator { identity: &Identity, config: Config }` offers, then dials: it vets every punched path, connects the session over the first usable path with `Session::connect` and adds the others with `Session::add_subflow`. `Endpoint::Responder { acceptor: Arc<Acceptor> }` waits for the offer, answers, and hands every punched path to the acceptor, which makes the session and adds further paths as subflows. `Role` is `Initiator` or `Responder`, for `punch`. The initiator's `Config` and the responder's `Acceptor` carry the identity policy; the driver adds none.
3. **Options.** `PunchOptions` has the same fields and defaults as the sidecar `punch` request: `tcp_sockets` (4, at most 8), `udp_sockets` (0, at most 8), `public_ip` (`127.0.0.1`, the mapping of every socket when `observers` is `None`), `observers` (`None`, or the resolved address observers of NAT traversal item 1), `police` (`None`, or `Policing { floor_bps, burst }` with burst 500 ms), `lead` (2 s), `window` (20 s) and `answer_margin` (`None`, responder only, see Offers). `tcp_sockets + udp_sockets` of 0 is a `Usage` error. The driver binds `0.0.0.0` with ephemeral ports and holds them until the punch ends.
4. **Relay.** The driver never falls back to a relay or to local execution. A failed punch returns the error of item 6, and the embedder decides whether to dial a relay with `relay::RelayDialer` and `PathManager`.
5. **Paths.** `Punched::vet(prefix)` (initiator) checks every path with the policing check when `police` is set and returns `Vetting { usable, policed, failed }` with the paths named `<prefix>-<i>` for TCP and `<prefix>-u` for UDP. `Punched::accept_with(handler)` (responder) serves the policing check on each path when the offer asked for it, then calls `handler(PunchedPath)` for it in its own task, and returns how many paths were punched. `PunchedPath` is `Tcp(TcpStream)` or `Udp(UdpPath)` and is a `Transport`. `punch_session` is these calls followed by the session step of item 2.
6. **Errors.** `PunchError` has a kind (`Usage` or `Infrastructure`) and a message. A failure after this side's NAT was classified carries the one-line report of NAT traversal item 8 appended to its message after `; `, and `PunchError::report()` returns the report alone, with `nat`, `peer_nat` and `nat_error` as in that item. Display prints the message with the report. The initiator's report ends with `; udp: did not open: <reason>` under the conditions of item 8, and `PunchedSession::info.report` holds it. When every vetted path is dropped, the error says how many were policed and how many failed their check, and carries the report.
7. **Timing and cancellation.** The initiator waits `lead + window` for its answers. The responder waits `lead + window + 60 s` for the offer, and `window` after the punch for the first session. Dropping the returned future cancels the punch, closes the sockets and aborts the tasks it started. The driver never blocks a thread and never creates a runtime.
8. **One implementation.** The sidecar `punch` operation parses its request into `PunchOptions`, calls `driver::punch` with its `ControlRendezvous`, then names, vets or accepts the paths with item 5 and builds its reply. Its reply fields, the `path_policed` event and the report line are those of [Sidecar interface](#link-sidecar) and NAT traversal item 8, unchanged.

#### Sidecar interface <!-- id: link-sidecar -->

> Python starts one executable per node and talks to it over local sockets. No Python extension is linked.

**Appendix.** This subsection is the last of the letify-link section on purpose. The library, described in the subsections above, is the product; the sidecar is one embedder of it, the binding that the pure-Python package uses. An application that links the crate does not use this interface and owes it nothing.

The sidecar is a binary named `letify-link`, built for each wheel and installed in `letify/remoting/lib/`. The package stays pure Python.

1. **Control channel.** `letify-link serve --control PATH --key PATH [--stream-dir DIR]` starts the sidecar. On Unix the sidecar binds a Unix domain socket at `PATH` with mode 0600, and no other user can connect at any moment: it creates a directory with mode 0700 next to `PATH`, binds the socket inside it, sets mode 0600 and renames the socket to `PATH`, so the socket never exists with the default mode in a place others can reach. It refuses to start, with an error naming the directory, when the parent directory of `PATH` or the `--stream-dir` is writable by every user and does not have the sticky bit, because any user could replace the socket there. Group write is allowed, because the default umask 002 gives every new directory that mode on systems with a private group per user. On Windows, or when `PATH` is the word `tcp`, it binds a loopback TCP port chosen by the operating system. It accepts exactly one connection, the control channel, and closes the listener. When the key file is missing it is created with mode 0600 as in [Relay](#link-relay) item 14. After binding, the sidecar prints one line of JSON on standard output: `{"event":"ready","node_id":"<64 hex>","control":"unix:<path>"}` or `"control":"tcp:127.0.0.1:<port>","token":"<64 hex>"}`. Python reads that line, then connects.
   - **Control token.** On the loopback TCP channel any local process can connect first, so the channel is guarded by a token. The sidecar draws 32 random bytes from the operating system, prints them as 64 lowercase hex characters in the `token` field of the ready line, and requires the first control message to be `{"op":"auth","token":"<64 hex>"}`. The reply is `{"ok":true}`. A connection whose first message does not arrive within 5 s, is anything else, or is an `auth` with a wrong token is closed, and the sidecar keeps listening for the next connection. Connections are checked at the same time, so a silent connection delays no other and the first that authenticates takes the channel. The listener closes after that connection, so a local process cannot take the channel from Python by connecting early. The token is compared in constant time. A Unix socket has no token: its mode 0600 admits only the user, and the ready line carries no `token` field.
   - **Framing.** Each message is a 4-byte big-endian length followed by that many bytes of UTF-8 JSON, one object. The length is at most 1 MiB; a longer frame closes the control channel.
   - **Requests** are objects with `id` (an integer chosen by Python) and `op`. Each request gets exactly one reply with the same `id`, in completion order, not request order: `{"id":1,"ok":true,...}` or `{"id":1,"ok":false,"error":"<text>","kind":"<kind>"}`. `kind` is `usage` for a malformed or unknown request, `infrastructure` for a failure a new attempt may cure (connection lost, handshake refused, no candidate answered, punch window closed) and `closed` for a session or stream that was closed on purpose.
   - **Events** are objects with `event` and no `id`.
   - **Operations.** Bytes in messages (rendezvous payloads) are lowercase hex. A node id is 64 hex characters. An address is `host:port`.

     | `op` | Request fields | Reply fields |
     |---|---|---|
     | `listen` | `allow`: node ids that may start a session; `bind`: optional TCP address to listen on | `listener`: integer; `addr`: the bound address when `bind` was given |
     | `open_session` | `peer`: node id; `candidates`: see below; `config`: optional `keepalive_ms`, `resume_window_s`, `handshake_timeout_ms`, `start_timeout_ms` (how long to wait for the first handshake, default 60000) | `session`: integer; `peer` |
     | `punch` | `peer`: node id; `role`: `initiator` or `responder`; `sockets`: TCP sockets, 0 to 8 (default 4); `udp`: probing UDP sockets, 0 to 8 (default 0), of which a punch yields at most one UDP path; `observers`: where the mappings come from, see item 3; `public_ip`: optional address reported as the mapping of every socket when `observers` is absent (default `127.0.0.1`); `police`: optional `{"floor_bps", "burst_ms"}`, the initiator's policing check; `lead_ms`, `window_ms`: optional; `answer_margin_ms`: optional, responder only, see Offers; `listener`: required for the responder | initiator: `punched`: names usable as candidates, `policed`: names of paths that were dropped, `nat`: this side's classification, `peer_nat`: the other side's, `mapped`: `{"tcp": [...], "udp": [...]}`, the addresses this side offered, `report`: the one-line account of [NAT traversal](#link-nat) item 8; responder: `sockets`: how many paths were punched, `nat`, `peer_nat`, `mapped` as for the initiator |
     | `rendezvous_message` | `from`: node id; `message`: hex | none besides `ok` |
     | `paths` | `session` | `paths`: `[{"id","kind","sent_bytes","received_bytes","acked_bytes","rtt_ms","srtt_ms","window","probe_rate"}]`, where `kind` is `"tcp"`, `"udp"` or `"relay"`, the transport kind of the candidate the subflow came from, and null on a session the other side started |
     | `open_stream` | `session`; `priority`: optional, `interactive` (default) or `bulk`, as Session item 7 says | `stream`: integer; `socket`: local stream socket; `secret`: present only for a `tcp:` socket |
     | `close` | exactly one of `session`, `listener` | none besides `ok` |
     | `sign` | `domain`: ASCII text of 14 to 64 characters that starts with `letify-signal `; `message`: hex, at most 8 KiB | `signature`: 128 hex characters, the ed25519 signature by this node's key over the bytes of `domain`, a newline byte and `message` |
     | `verify` | `node`: node id; `domain` and `message` as for `sign`; `signature`: 128 hex | `valid`: true when the signature verifies under `node` with the strict rule of [Identity](#link-identity) |

   - **Candidates.** Each is `{"name":"<label>","tcp":"host:port"}`, a TCP connection the sidecar dials and redials, or `{"name":"<label>","punched":"<name>"}`, a path that `punch` returned: a punched TCP socket, or a UDP path (a QUIC connection over a punched UDP socket, kind `Udp`). A punched path is used once. Candidates are dialed together and the session starts on the first that completes the handshake, as [Paths and the path manager](#link-paths) item 1 says. The reply to `open_session` comes when the session has started. A session whose peer is not in the `allow` list of the other side fails with kind `infrastructure`.
   - **Events sent by the sidecar.**

     | `event` | Fields |
     |---|---|
     | `path_added` | `session`, `name` |
     | `path_lost` | `session`, `name`, `reason` |
     | `path_probe` | `session`, `name`, `throughput` (bytes per second), `rtt_ms` or null |
     | `path_preferred` | `session`, `from` or null, `to` |
     | `path_policed` | `peer`, `name`, `proto` (`tcp` or `udp`), `up_bps`, `down_bps`: a punched path that answered pings but delivered under a twentieth of the floor, dropped before any session used it |
     | `session_incoming` | `listener`, `session`, `peer` |
     | `session_closed` | `session`, `reason` |
     | `stream_incoming` | `session`, `stream`, `socket`, `secret` (only for a `tcp:` socket) |
     | `rendezvous_out` | `to`: node id; `message`: hex |

2. **Streams.** `open_stream` binds a local stream socket, replies with its address and waits up to 30 s for Python to connect to it. The address is `unix:<path>` or `tcp:127.0.0.1:<port>`. A Unix socket is `<private>/s<N>` with mode 0600, where `<private>` is a directory with mode 0700 that the sidecar creates inside `stream-dir` (which defaults to the directory of the control socket) and removes when it exits, and `N` counts from 1; on the loopback fallback it is a port. After the connection the sidecar copies bytes both ways between the local socket and the session stream. End of file on one side ends that direction of the other with a shutdown, and the sidecar removes the socket file once the connection is made. An incoming stream is announced with `stream_incoming`, which carries its own local socket and is connected the same way. A stream that nobody connects to within 30 s is closed. Python never sees a path. A `tcp:` stream socket is reachable by every local process, so it carries a `secret`: 64 lowercase hex characters from 32 random bytes of the operating system, new for each stream, in the `open_stream` reply and the `stream_incoming` event. The first 32 bytes a client sends on the socket must be those bytes. The sidecar compares them in constant time, closes a connection that sends other bytes or none within 5 s, and keeps waiting for the right one until the 30 s are over. Connections are checked concurrently, so a silent stray connection delays no other. The secret is required on every platform; a `unix:` socket has none, because its mode 0600 limits it to the owner.
3. **Rendezvous.** In the sidecar, `ControlRendezvous` implements the `Rendezvous` trait: `send` emits `rendezvous_out` and `recv` returns what `rendezvous_message` supplied. `rendezvous_out` carries the message and the node it is for, and Python delivers it through whichever bootstrap reaches that node. `punch` is the one operation that uses it.
   - **Offers.** The initiator binds `sockets` TCP sockets and `udp` UDP sockets, works out their mappings, and sends one `PunchOffer` for TCP and one for UDP (each only when its count is above 0) with the same `start_at_ms` = now + `lead_ms` (default 2000) and `until_ms` = `start_at_ms` + `window_ms` (default 20000). Each offer carries the mappings, the sender's NAT type and a flag that says a policing check follows on every punched path. The responder takes the first offer and any other that arrives within 400 ms, answers each protocol it also has sockets for with its own mappings and NAT type, and ignores the others. Both then punch TCP and UDP at the same time with the earlier `until_ms`, and the punch succeeds when one protocol has at least one path. It fails with kind `infrastructure` only when none has.
   - **Answer start.** A responder whose request has `answer_margin_ms` names the start of the punch itself. It computes `now + answer_margin_ms` once, at the time it answers, and answers every protocol with `start_at_ms` = the earlier of that and the offered `start_at_ms`, and `until_ms` = that start plus the offered window (`until_ms` - `start_at_ms` of the offer). The initiator adopts the start of the answer when it is earlier than its own, and the earlier of the two `until_ms`. Both sides then dial from the answered start, so the wait for the offered `start_at_ms` ends when the answer is received, not at `lead_ms`. A responder with no `answer_margin_ms` repeats the offered start and stop times as before, so an older responder works with a newer initiator. A newer responder works with an older initiator because that initiator never sends `answer_margin_ms`. A start in the past is not an error: the side that holds the answer dials at once, and the other side retries until `until_ms`. The two clocks are assumed to agree within about a second, as before, because the start is an absolute unix time.
   - **Mappings.** With `observers` absent, the mappings are the bound addresses with `public_ip` in place of the local IP, which is exact on a network without a NAT. With `observers` set, the sidecar asks address observers (the `AddressObserver` list of this crate) from the first UDP socket, one after another, and classifies the NAT as [Rendezvous](#rendezvous) says. `observers` is `"default"`, which means the environment variable `LETIFY_LINK_STUN` (comma separated `host:port`, used by tests) and otherwise the default STUN servers, or a list of `host:port` STUN servers. Fewer than three answers fail the punch with kind `infrastructure` and the count that answered: the sidecar does not guess a mapping. Each UDP socket's mapping is what the first observer reports for it, and the first socket's is the last mapping of the classification. A TCP socket cannot be observed over UDP, so its mapping is the public IP of the UDP classification with the socket's own port. When the NAT is symmetric with a step other than 0, the offered port of TCP socket `i` is the first UDP mapping advanced by `step * (i + 1)`, so the peer's prediction aims at the port the NAT is expected to hand out next.
   - **UDP paths.** The UDP punch of [Rendezvous](#rendezvous) sends probes from the UDP sockets to the peer's mappings. The destinations are the peer's mapping when its NAT is not symmetric, and its predicted ports (`predicted_destinations`, 16 ports) when it is symmetric with a step. When the peer is symmetric with no step, this side sprays 256 random ports on the peer's IP, and when this side is also symmetric with no step it binds 256 sockets as well (the many-port birthday attempt). The initiator's socket that gets the first answer carries a QUIC connection to the address that answered, and the responder accepts it on whichever of its probing sockets the handshake reaches, as NAT traversal item 4 says and UDP paths, Session item 6, describes. The result is a candidate of kind `Udp`, one per punch.
   - **Policing.** When the initiator's offer has the policing flag, each punched path is checked before anything else uses it: the initiator runs the check of Policing detection as the client with the `floor_bps` and `burst_ms` of `police`, and the responder runs it as the server and sees a dropped path as a closed one. A path with a `Policed` verdict, or one on which the check fails, is closed, emits `path_policed` on the initiator, and is not returned or handed to the acceptor. The initiator's reply lists the dropped names in `policed`. When every path is dropped, the punch fails with kind `infrastructure` and a message that names the policing.
   - **Responder.** The responder hands each punched path to the acceptor of `listener`, which routes it as a new session or as a subflow of a live one.
4. **Remote start.** The bootstrap (ssh, `colab exec`, the Kaggle API) starts the remote sidecar with the local public key and the first rendezvous message, and gets the remote public key and its reply. After that, no frame uses the bootstrap.
5. **Lifetime.** The sidecar exits when its control channel closes, so a crashed Python process leaves no sidecar and no billing path, as the lease rule in [Sessions](#sessions) requires. Closing the channel ends every session without a Close frame, so the peer sees a lost connection. The Python binding, `letify/transport/linkd.py`, finds the executable in `letify/remoting/lib/`, then on `PATH`. The environment variable `LETIFY_LINK_BIN`, which tests use, names an executable that is tried before all of these.
6. **Absence.** A platform whose wheel has no `letify-link` skips every letify-link path with the reason `letify-link is not in this wheel`. letify does not fall back to local execution.
7. **Bootstrap and the worker channel.** `link = "letify-link"`, or no `link` key, in a shell account entry makes the worker channel and the transfer streams letify-link streams. The worker channel is an interactive stream and each transfer stream is a bulk one, as [Session](#link-session) item 7 says. The setting is the default: an entry without it makes the worker channel and the transfer streams letify-link streams, and `link = "ssh"` keeps the ssh data path. ssh is then the bootstrap only, used once per connection for three things. The ssh command is the plain one for the account, direct ssh to its `address`: a link account runs no strategy race and no probe, because the data path is the session and not an ssh link. `Shell.link()` on such an account returns that command with no connection of its own, and its `rtt_ms` and `upload_bps` are the session's, as [Several connections at once](#parallel-placement) says. A `Shell` account with no `address` is refused with `<alias> has no 'address' field`, because forward SSH is the only way it can be bootstrapped. An account with no address that is reached through a command channel or an agent starts its session from punched candidates only, as item 8 and [Agent and pairing](#link-agent) item 11 say. When no path punches, the connect fails with `<alias> has no address and no punched path connected` and the reason the sidecar gave.
   - **The binary.** The remote needs a `letify-link` executable. The account's `link_binary` names one on the remote. Without it, letify takes the binary out of the wheel of its own version on the remote, by running `install.remote_link_source` through the command channel. When the file is missing or not executable, the connect fails with `letify-link is not on <alias> at <path>`.
   - **Development upload.** A development option for trying link mode before a released wheel carries `letify-link`. The account's `link_binary_upload = "<local path>"`, or the environment variable `LETIFY_LINK_UPLOAD` when the account does not set it, names a local Linux binary (for example `letify-core/target/release/letify-link`). letify uploads it to the runtime once per runtime and uses it, so neither `link_binary` nor the wheel is consulted; when an account sets both `link_binary` and `link_binary_upload`, the upload wins. The steps run in this order, each through the provider's own channel:
     1. **Platform check.** The local file must be an ELF executable. One remote program prints `platform.system()` and `platform.machine()` (the `uname -m` value) and whether the cache below holds the file. The local ELF machine field must match the runtime (`x86_64` is 62, `aarch64` is 183) and the system must be `Linux`. A mismatch is refused with `letify-link upload: <path> is built for <local arch> but <alias> is <system> <machine>`; a file that is not ELF is refused naming the path. Nothing is uploaded after a refusal.
     2. **Cache.** The runtime path is `<workspace>/.letify/bin/letify-link-<sha256 first 16 hex>`, where `<workspace>` is the provider's `workspace_root`. When that file exists with the size and sha256 of the local file and is executable, the upload is skipped, so a second session of the same runtime (or a later session of a persistent machine) reuses it.
     3. **Transfer.** On a shell account the bytes go over the ssh command's standard input (`cat > <path>.part`). On Colab and Kaggle they go through the command channel in chunks of 4 MiB (`UPLOAD_CHUNK`), each call carrying the chunk as base64 and its byte offset; the remote program writes at that offset in `<path>.part`, so a repeated call is harmless. A 10 MiB file takes 3 chunk calls, plus one call for the platform check and one to finish: at 1 s per call, 5 s.
     4. **Verify.** The final remote program checks the size and sha256 of `<path>.part` against the local values, then sets mode 0700 and renames it to `<path>`. A mismatch deletes the part file and fails the connect with `letify-link upload: checksum mismatch on <alias>: expected <sha256>, got <sha256>`. A failed upload never falls back to the wheel.

     The uploaded path is then the `link_binary` of the connect, so a missing file fails as above. The option is for development: the binary must be built for the runtime by the user, and nothing records its version.
   - **The shim.** letify runs `letify/transport/linkshim.py`, a standard-library program, with the remote's Python over ssh. The shim starts the remote sidecar, listens on a TCP port with only the local node id in `allow`, and prints one line of JSON with the remote node id and the port. The local side dials the account's `address` at that port as a `tcp` candidate, when the account has an `address`. The shim and the local side then exchange rendezvous messages as JSON lines on the ssh command's standard input and output (`rendezvous_out` from one side is `rendezvous_message` on the other), which is what the `punch` operation uses when the account sets `link_punch = true` or has no `address`. For a punch the local side asks for 4 TCP sockets and 1 UDP socket, `observers` `"default"` (an account with an `address` keeps `public_ip` = `address`, because that address is reachable) and the policing check with a floor of 1 MiB/s and bursts of 500 ms, and the shim, as the responder, answers with the same counts.
   - **The hand-over.** When the session has started, the local side tells the shim, the shim closes its standard output and keeps running without ssh, and the ssh command ends. The shim exits when its session closes, so the remote holds nothing after the lease ends.

   Then no frame uses ssh. The local `LinkChannel` opens a stream with `open_stream` and speaks the framed worker protocol on it. The shim accepts each stream and starts the same worker program that ssh starts today, the bootstrap stub of [Channels](#channels), with the stream socket as its standard input and output. Each parallel transfer of [Several connections at once](#parallel-placement) is one more stream of the same session, so it needs no further punch and no further ssh connection. The session keeps the worker channel across a lost path as [Session](#link-session) item 5 says: the call sees a pause, not an error.

   **The first line of a stream.** The shim cannot tell what a stream is for, so the local side opens each with one line of JSON before anything else, of at most 4096 bytes, which the shim reads one byte at a time so that nothing after the newline is consumed. `{"kind":"worker","token":"<hex>"}` asks for a new worker, as above. `{"kind":"door","path":"<door>","token":"<hex>"}` asks for the second door of a running worker ([Taking over a running call](#run-takeover)): the shim runs the relay program of that section with the stream as its standard input and output, so the stream carries the same frames a relay over ssh carries. `{"kind":"stderr","token":"<hex>"}` asks for the tail of a worker's standard error. `{"kind":"probe","token":"<hex>"}` asks for the probe endpoint of item 7, below. `{"kind":"exec","token":"<hex>","argv_bytes":<n>,"timeout_s":<s>,"max_output":<n>}` asks the shim to run one helper command, as the exec stream below says. `token` is 1 to 32 lowercase hex characters chosen by the local side for the stream. The shim keeps the standard error of the worker or relay that served a token in a file of the shim's private directory named by the token. A stream with an unknown kind, an invalid token or no line within 10 s is closed.

   **Resume window and lease.** The resume window of a session is the lease of [Sessions](#sessions) item 3, `letify.runtime.lease.GRACE` (300 s), so a session never outlives what the lease allows. The local side passes it as `resume_window_s` of `open_session`, the shim passes it as `resume_window_s` of its `listen`, and the shim leaves after the same number of seconds with no live path on any of its sessions. A session ends at the first of the lease and the resume window, and the remote then holds nothing.

   **Worker standard error.** When the worker or the relay of a stream ends before the local side has read its hello, `LinkChannel` opens one more stream with the `stderr` line and the stream's token. The shim answers with the last 40 lines of the file and closes. The startup failure then names the stream and quotes those lines, as `PersistentChannel` quotes the tail of the ssh command's standard error. A failure to fetch the tail adds nothing and hides nothing.

   **Taking over a call.** The run record of [Taking over a running call](#run-takeover) carries a `link` object for a worker that was reached through a session: `node_id`, the remote node id; `endpoint`, the `address:port` the shim listens on; and `local_node`, the node id of the owner. The shim accepts a session from every node id in its `allow` list at any time while it runs, so a second session is a second owner, and it leaves only when no session has a live path for the resume window. A new owner opens a session to `endpoint` with the account's own key (`~/.letify/accounts/<alias>/link.key`), opens one stream with a `door` line, adopts the call on it and speaks the frames of [Channels](#channels). It uses no ssh. A new owner whose node id differs from `local_node`, which is a second machine or a second key, is refused with `UnsupportedMode` saying so, because the shim's `allow` list would need that node id added. Adding it is later work: it needs one more ssh command that reaches the running shim, which has no standard input after the hand-over, and is not built.

   The connect fails with its reason when any step fails: the binary is missing, the shim reports an error, the handshake is refused, or no candidate answers within `start_timeout_ms`. It does not use the ssh data path instead, unless the account says `link = "ssh"`, which is the only way to the ssh data path. [Link floor](#link-floor) and [Choosing a link](#choosing-a-link) apply to the session's measured rates, not to the idle probe of the sidecar (one 16 KiB record, a lower bound that reported 0.15 MiB/s on a link that carried 27.8 MiB/s). Once the session is up and before the hand-over, the local side measures it with the probe of [Choosing a link](#choosing-a-link): up to 30 round trips with a discarded warm-up, then up to 2 s of transfer in each direction, ended early on a settled round trip or a rate of at least twice `min_mib_per_s` as that section says, on one stream of the session in the `bulk` class opened with the `probe` kind below. The rates are those of the session, the sum over its subflows, and the round trip is the median of the 30. `max_rtt_ms` and `min_mib_per_s` are held to those numbers. A session below either closes and the connect fails with `ProviderUnavailable` and the floor rejection of [Link floor](#link-floor), naming both settings, both rates and the round trip, and the policing pattern when one direction is tens of times the other. A probe that cannot run (the stream cannot open, the shim answers out of order) fails the connect with the reason, because a link that cannot be measured has not cleared the floor. **The path set settles first.** The reply to `open_session` comes when the first candidate has completed the handshake, and the others join afterwards, each after its own handshake. The probe therefore waits until every candidate has either joined (`path_added`) or been lost (`path_lost`), at most `SETTLE_S` (10 s) after the session opened. The wait counts in the `session` phase. When it expires the probe runs over the paths that exist, and the floor is held to what they measure, so a slow set is refused and never accepted on the strength of paths that were still joining. The measured round trip, upload and download are kept on the `LinkRemote` as `rtt_ms`, `upload_bps` and `download_bps`, and the transfer decision of [Several connections at once](#parallel-placement) reads them in place of the sidecar's idle `probe_rate`.

   **The probe stream.** `{"kind":"probe","token":"<hex>"}` asks the shim to answer the probe of [Choosing a link](#choosing-a-link) on the stream: it echoes a round trip request, discards the bytes of an upload and reports their total, and sends bytes for a requested number of seconds for a download. It starts no process.

   **The exec stream.** With `link = "letify-link"`, every helper command letify runs on the machine after the connect is one `exec` stream of the session: the telemetry and busy-card queries (`nvidia-smi`), the worker listing and the worker stop of [Workers on a shell host](#shell-workers). None of them opens an ssh connection or uses the provider's command channel. A helper command issued before the session exists (the account's card discovery at reservation, `letify check`) still uses the bootstrap's route, because there is no session to carry it. The header of the stream is the line above with `argv_bytes` (1 to 1048576), `timeout_s` (a number from 1 to 600) and `max_output` (an integer from 1 to 16777216). Exactly `argv_bytes` bytes of a JSON array of strings follow the newline: the program and its arguments, at least one element, with no shell and no string to be split. The shim runs the array with `subprocess.Popen` and no shell, in the shim's working directory and environment, with standard input empty. The shim answers with frames: one byte `o` (standard output), `e` (standard error) or `x` (the end), a 4-byte big-endian length and that many bytes. The end frame carries a JSON object `{"status":<int>,"timed_out":<bool>,"truncated":<bool>}` and the shim closes the stream after it. `status` is the exit status, negative for the number of the signal that ended the process, and -1 when the program did not start. The shim kills the process when `timeout_s` passes or when the standard output and standard error together exceed `max_output` bytes, and the end frame says which. A malformed header or array closes the stream with no frame. `LinkRemote.exec(argv, timeout_s)` is the local side. It returns the status, the two outputs, and the two flags, and it raises `RuntimeFailure` when the stream closes before the end frame. It never wraps `argv` in a shell. A caller that needs a shell passes `["sh", "-c", ...]` itself, which no letify helper does. The stream adds no authority: the shim runs as the account's user on the machine, the session admits only the node ids in the shim's `allow` list, and the bootstrap command channel that started the shim already ran any command as that user. The caps on time and output bound what one stream costs the machine.

   **Announced lines.** The connect prints one line per decision to standard error with the `letify: ` prefix of [Choosing a link](#choosing-a-link), through the same printer, and `Launcher(announce=False)` prints none of them. The lines, in order, with `<alias>` the account:
   - `<alias> letify-link: binary <path> from <the account|the wheel|an upload|the machine's cache> (<size> MiB) in <N> s`, the size only for an upload or a cached upload.
   - `<alias> letify-link: bootstrapping over <ssh|the command channel>, round trip <N> ms` (the round trip only when the channel measured one), printed once the channel to the shim is open.
   - `<alias> letify-link: shim ready in <N> s`.
   - `<alias> letify-link: NAT <local type> here, <peer type> there`, after a punch, followed by `<alias> letify-link: punch <report>` with the report of [NAT traversal](#link-nat) item 8. When an attempt fails, the same two lines are printed for it before the next attempt starts or the connect fails, with `attempt <K>` after `punch`. When the failure came from classification, or the sidecar gave no detail, the NAT line reads `NAT unknown here (<reason>), unknown there` and is not left out. The error of a connect that fails names every attempt with its lead, its window and its report.
   - `<alias> letify-link: path <tcp|udp|relay> <direct|punched> rtt <N> ms`, one line per subflow of the session, printed after the probe so that every subflow that joined during it is listed.
   - `<alias> letify-link: probe round trip <N> ms, up <N> MiB/s, down <N> MiB/s over <K> path(s)`.
   - `<alias> letify-link: chose the session` when the floor is cleared, or `<alias> letify-link: rejected, <reasons>` when it is not.
   - `<alias> letify-link: connected in <N> s (bootstrap <N>, binary <N>, shim <N>, punch <N>, session <N>, probe <N>)`, the phases in seconds. `bootstrap` is the start of the channel to the shim, `binary` the preparation of the remote binary, `shim` the wait for its ready line, `punch` the hole punch (0 with none), `session` the opening of the session and `probe` the bulk probe. The same figures are kept on `LinkRemote.phases`.

8. **Bootstrap over a command channel (Colab and Kaggle).** `link = "letify-link"`, or no `link` key, on a `colab` or `kaggle` account carries the worker channel and the transfer streams over a session, with no ssh server and no strategy race. These runtimes have no inbound TCP and no address, so the session starts from punched candidates only, as item 7 says for an account with no address. The bootstrap is the provider's own command channel, which runs one Python program on the runtime and returns what it printed: `colab exec` for Colab, and `eval` on the open kernel bridge for Kaggle. That channel costs seconds per call and has no standard input, so three pieces replace the ssh command of item 7.
   - **The binary.** The same as item 7: the account's `link_binary`, or `letify-link` taken out of the wheel of letify's own version by running `install.remote_link_source` through the command channel. A missing or non-executable file fails the connect with `<alias> cannot connect over letify-link: letify-link is not at <path>`.
   - **Development upload.** The account's `link_binary_upload` (or `LETIFY_LINK_UPLOAD`) of item 7 applies to `colab` and `kaggle` accounts, and the binary goes through the command channel in chunks as item 7 describes.
   - **The mailbox.** `letify/transport/linkpump.py`, a standard-library program, is started once through the command channel as a detached process. It starts the shim of item 7 with pipes, appends every complete line the shim prints to an outbox file, and feeds every line appended to an inbox file to the shim's standard input, so the shim is unchanged. The local side then loops on the command channel: each call appends the pending lines to the inbox, waits up to 0.5 s for the outbox to grow past the byte offset the caller holds, and returns the new lines and the new offset. Each call is a poll and a send in one, so nothing is lost when a call is slow. `letify/transport/linkchannel.py` defines `Bootstrap`, with `send_line`, `recv_line`, `stderr_text` and `close`, and `connect` takes a function that returns one. An ssh command is one implementation (`PopenBootstrap`) and the mailbox is the other (`MailboxBootstrap`), so the rest of the connect is the same code for both. If the pump or the shim exits, the outbox ends with an `eof` line holding the tail of the shim's standard error, and the connect fails with that tail. **Close ends the runtime side.** `MailboxBootstrap.close` makes one last call, `op` `close`. The pump then stops the shim, which stops its sidecar, and removes its directory. When the shim has already said `handed_over`, which the pump knows from reading that line before it makes the line readable, so a close that follows at once is too late to end the shim, the pump leaves the shim alone, because it serves the session and ends by itself under the idle rules of item 7, and only removes the directory and exits. A pump that no call has reached for `IDLE_S` (120 s) does the same, so a client that died leaves nothing behind. The shim, when its standard input ends before the hand-over, stops its sidecar before it exits. After a close before the hand-over, no process the bootstrap started is alive and its directory is gone within 5 s, and a test pins it.
   - **Timing from the measured round trip.** After the pump starts, the local side makes 2 calls that wait for nothing and takes the longer as the bootstrap round trip `rtt`. A message from one sidecar reaches the other in at most one `rtt` (the call that carries it is in flight for at most `rtt` and the next one carries it), so a punch offer and its answer need at most 2 `rtt`. The rules are:
     - `lead_ms = max(2000, ceil(3 * rtt_ms))`, passed to the sidecar's `punch` in place of its default of 2000, so the offer is at the responder, and the answer back, before the start time.
     - `answer_margin_ms = max(500, ceil(rtt_ms))`, passed to the responder's `punch` through the shim (and through the agent's `punch` command), so the responder names its own start as the Answer start bullet of this section says. The answer needs at most one `rtt` to reach the initiator, so the initiator holds the start before it is due, and the wait after the answer arrives is at most the margin less the time the answer took. `lead_ms` stays the initiator's bound on how long it waits for the answer. A shim of an older letify ignores the field and the punch starts at `lead_ms` as before.
     - The shim gets `SHIM_TIMEOUT` (60 s) plus 10 `rtt` to print its ready line.
     - The window is `window_ms` 20000 for the first attempt.
   - **One retry.** When the first punch yields no usable path, the local side measures `rtt` again, and punches once more with `lead_ms` from the new `rtt` and `window_ms` 60000 (3 times the first), the birthday window of [Rendezvous](#rendezvous) for a symmetric NAT. It sends the shim a new `punch` command with the same two values. When the second attempt also yields no path, the connect fails with `<alias> has no address and no punched path connected` followed by both attempts, each as `attempt <n> (lead <lead> ms, window <window> ms): <reason>`. There is never a third attempt and never a path other than a punched one. An ssh bootstrap (item 7) keeps one attempt with the sidecar's default lead and window, because its round trip is not a rendezvous cost.
   - **The worker command.** The shim starts each stream's worker and relay with the interpreter the account names. The provider's `remote_command` wrapper applies to them as it does to the ssh command of a worker: the local side passes the shim the complete shell command for a worker (`worker_command`) and the prefix of one for a relay (`relay_command`, to which the shim appends the quoted door path), each already wrapped by `remote_command`. Colab's wrapper sets `LD_LIBRARY_PATH` to the driver library directory, so a worker reached through the mailbox sees the GPU. Kaggle's wrapper sets `LD_LIBRARY_PATH` to the value the kernel reports, as it does for a worker over ssh. With neither key the shim runs the interpreter directly, as item 7 says.
   - **No fallback.** A failed connect raises `ProviderUnavailable` with the reason. A Colab account that sets both `channel = "exec"` and `link = "letify-link"` is refused by name, because the two ask for different channels. A Kaggle account with no `link` key or `link = "letify-link"` does not fall back to the kernel bridge as an account with `link = "ssh"` does.
   - **After the hand-over.** The mailbox ends once the shim says `handed_over`. The command channel keeps serving what it served before (a Colab keep-alive, a Kaggle kernel bridge), and `Colab.link()` and `Kaggle.link()` return the session's measurements with no ssh command: asking such a link for an ssh command raises `RuntimeFailure`.
9. **Bootstrap over the signalling service.** `letify/transport/linksignal.py` carries the `Bootstrap` of item 7 over the mailbox of [Signalling service](#link-signal). It uses the sidecar's `sign` and `verify` and adds no Python dependency. `SignalClient(daemon, base_url)` signs and sends `POST /send/<to>` and long polls `GET /recv/<own id>`, with `http.client` from the standard library on kept connections (Signalling service item 1, Connections). `SignalBootstrap(client, peer)` implements `send_line`, `recv_line`, `stderr_text`, `close` and `rtt_s`: each line is put in a signed envelope for the node `peer`, and each envelope received is verified as the Signalling service trust model lists, so a line that arrives unsigned, wrongly signed, stale, replayed or for another node is dropped and counted in `stderr_text`. A line whose envelope would pass 4096 bytes raises `OSError` naming the size and the cap, and is not split. The first line `connect_over` writes (the config line) is reduced to the lean config of Signalling service item 7. `SignalAgent` is the program on the address-less machine: it holds its own configuration (the `letify-link` binary, the Python, the paired node ids), reads its mailbox, runs `linkshim.py` for a paired node that sends a valid config line, and relays the shim's lines back in envelopes. The mailbox identity is the node key that signs the requests and envelopes of each side. On the local side it is the key file `connect_over` uses for its own sidecar, so the envelope's `from` is the node id the shim allows. The shim's sidecar has a throwaway key of its own, and its node id reaches the local side in the agent's signed `ready` line, which is how the local side learns whom to open the session with. A start that fails (the agent does not answer a ping in 30 s, the service is down) raises `ProviderUnavailable` with the reason from `connect_over`. Pairing and the persistent agent process are in [Agent and pairing](#link-agent); `SignalAgent` serves one paired node and its installation is not part of this item.
10. **Trace.** The sidecar writes a diagnostic trace only when asked. `LETIFY_LINK_TRACE=PATH` makes it append one JSON object per line to `PATH` for every open session, every `LETIFY_LINK_TRACE_MS` milliseconds (default 1000, at least 50). A binary built with `LETIFY_LINK_TRACE_DEFAULT=PATH` in its build environment uses `PATH` when `LETIFY_LINK_TRACE` is unset, which is how a binary that a bootstrap uploads to a remote machine is traced without an environment there. Without either the sidecar writes nothing and spawns no task. A binary built with `LETIFY_LINK_TRACE_MS_DEFAULT` does the same for the interval. A line holds `t_ms` (since the sidecar started), `unix_ms` (the wall clock), `session`, `cpu_ms` (user plus system time of the process, from `/proc/self/stat`, absent where that file is), the session's `unacked_bytes`, `reinjected` and `reorder_peak`, and `subflows`, one object per subflow with `id`, `sent`, `received`, `acked`, `inflight`, `window`, `bulk_cap`, `srtt_ms`, `delivery_rate` and, for a UDP path, `cwnd`, `lost` and `sent_packets`. Each subflow object also holds `kind` (`"tcp"`, `"udp"` or `"relay"`, from the path manager's `PathKinds` when the session has one, otherwise `"udp"` for a subflow that has a congestion gauge and `"tcp"` for one that has none), `gauged` (true when the subflow's transport reports congestion statistics, so `cwnd` and `lost` are absent exactly when `gauged` is false or no reading was taken yet), `window_limit` (the subflow's current window limit in bytes, between the configured window and `subflow_window_ceiling`) and `min_rtt_ms` (the lowest write to subflow ack time, `null` before the first). A UDP path gets a gauge whether the session received it directly or behind a `BoxTransport`, which is the form a punched candidate takes. The trace also writes an event line, which has `event` instead of `subflows`, when a subflow closes (`"event": "subflow_closed"` with `subflow`, `kind` and `reason`) and when the session fails (`"event": "session_failed"` with `reason`, the text `fail()` recorded). The reason of a closed subflow is `dead timeout: ...` when no record arrived for three keepalive intervals, `transport error: ...` when a read or write on the transport failed, `closed by caller` when `close_subflow` or `resume_now` dropped it (the path manager does so when it moves), and `session failed` when the session failed. An event line is written at the next sampling tick after the event and once only. The trace changes no behaviour of the session.
11. **The ssh stream.** A session reaches the sshd of the shim's machine by forwarding streams to a local port, with no ssh bootstrap. The experiment is the branch `feat/agent-ssh-stream`.
   - **The stream.** `{"kind":"ssh","token":"<hex>"}` asks the shim to open one TCP connection to its ssh target and copy bytes both ways between that connection and the stream, with no process started and no byte of the stream consumed beyond the header line. End of file on one side shuts down that direction of the other, and the two ends close when both directions have ended. The header names no host and no port, so the local side cannot choose the target.
   - **The target.** The ssh target is `host:port` and is the shim's own configuration, never a field of the stream or of the config line. It defaults to `127.0.0.1:22`. A shim started by `letify agent serve` takes it, in order, from `--ssh-target HOST:PORT`, from `ssh_target` in `~/.letify/agent/config.toml`, then the default; the agent passes it into the shim configuration of every conversation as it does the `binary`. A value that is not `host:port` with a port from 1 to 65535 is refused by `letify agent serve` before it starts.
   - **The local forward.** `LinkRemote.forward_ssh(port=0)` binds a TCP listener on `127.0.0.1` only, on `port` or on a free port when `port` is 0, and returns an `SshForward` with `port` and `close()`. Each accepted connection opens one stream of the session with priority `interactive`, sends the header above and copies bytes both ways as the stream does. A connection whose stream cannot be opened is closed at once and nothing else is affected. `SshForward.close()` closes the listener and every connection it carries, and `LinkRemote.close()` closes the forwards it made. `Tunnel.ssh_forward()` on an agent account returns the forward of the account's session, so `ssh -p <port> <user>@127.0.0.1` reaches the agent machine's sshd.
   - **Errors.** When the shim cannot connect to the target within 10 s, it closes the stream without sending a byte and logs `ssh target <host:port> refused: <reason>` to its standard error, and the local connection ends with end of file before any banner. A forward is never opened to another machine and never falls back to a direct connection. A session that is lost pauses the copies as [Session](#link-session) item 5 says and ends them when the session ends.

### Reverse SSH <!-- id: reverse-ssh -->

> An opt-in strategy for a remote machine that can reach the user's machine over SSH. It is not raced by default.

When an account sets `reverse_ssh`, the remote side opens an SSH connection to the user's machine and forwards a port back with `ssh -R`. It then takes rank 4 and the provider fallback moves to rank 5.

```toml
[lab_behind_nat]
kind = "shell"
reverse_ssh = { address = "home.example.com", port = 2222, user = "me" }
```

It is opt-in because it needs the user's machine to accept inbound SSH and needs a key on the remote side that can log in to it.

The key is per session. letify generates a new ed25519 key pair for each session and appends the public key to the user's `~/.ssh/authorized_keys` with `restrict,port-forwarding,command="/bin/false"` and the comment `letify-session <alias>`. The private key reaches the remote side through the rendezvous. Closing the link removes the line. Before a new session's key is added, every line carrying the `letify-session` marker for that alias is removed, so a crashed session never leaves a key behind.

#### Reverse SSH through a jump host <!-- id: reverse-ssh-jump -->

> `reverse_ssh` takes an optional `jump`, for a user's machine whose SSH server the internet reaches only through another server.

```toml
[colab_pro_plus]
reverse_ssh = { address = "168.188.127.175", port = 30008, user = "work", jump = { address = "jump.example.org", port = 20070, user = "root", key = "~/.ssh/id_jump" } }
```

With `jump`, `address` and `port` are the user's SSH server as the jump host reaches it, and the remote side connects to `<user>@<address>:<port>` through `-o ProxyCommand="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -i <session key> -W %h:%p -p <jump port> <jump user>@<jump address>"` and forwards its port back with `-R` as before. It is a ProxyCommand rather than `-J`, because the options given for the main hop on the command line do not reach a `-J` hop.

The per-session key authorizes both hops. Besides the user's own `~/.ssh/authorized_keys`, letify appends the session's public key to the jump host's `~/.ssh/authorized_keys` with `restrict,port-forwarding,permitopen="<address>:<port>",command="/bin/false"` and the comment `letify-session <alias>`, so the key opens a connection to the user's SSH server and nothing else. letify reaches the jump host from the user's machine with `ssh -i <jump key> -p <jump port> <jump user>@<jump address>`, `BatchMode=yes`, and edits the file there with a shell command; `key` is optional and defaults to the SSH client's own keys. Closing the link removes that line, and before a new session's key is added every line carrying the `letify-session` marker for that alias is removed from the jump host too, as on the user's machine. The jump key never leaves the user's machine.

A jump host that letify cannot log in to, or whose `authorized_keys` it cannot edit, fails the strategy with `reverse_ssh: the jump host <user>@<address>:<port> refused letify (<reason>)`, before anything is sent to the remote side.

### Colab <!-- id: colab-transport -->

> Colab is a `Shell` whose rendezvous is `colab exec`. It has no forward SSH, and its fallback is `colab exec` with the Colab file API.

The Colab CLI runs as `uv tool run --from google-colab-cli colab`, with `jupyter-kernel-client<1` pinned, because release 0.6.0 of the CLI calls an API that jupyter-kernel-client 1.0 removed. `colab new` and `colab stop` manage the session. `Colab.sessions()` reads `colab sessions` and returns the first word of each listing line. The CLI prints a session as `[<name>] <id> | Hardware: <hardware> | Variant: <variant>`, so a first word in square brackets gives the name inside them. A line starting with `[colab]` is a message from the CLI, such as `[colab] No active sessions found on server.`, and names no session, so an account with no session returns an empty list. `colab new` runs through the CLI's own Python with a request timeout of 600 s instead of google-auth's 120 s. google-auth binds `google.auth.transport.requests._DEFAULT_TIMEOUT` into `AuthorizedSession.request`'s signature when the module loads, so setting the module value alone changes nothing: the script sets it to 600 and wraps `AuthorizedSession.request` to default `timeout` to it, then calls the CLI's entry point `colab_cli.cli:main`. That is needed because the assignment request for an A100 can take longer than 120 s to answer and the CLI then fails with `ReadTimeout` while the server goes on assigning the machine. letify's own limit on `colab new` stays 900 s.

**An assignment with no session.** `colab new` can fail after Colab has already assigned a machine, for example with `ReadTimeout` after 120 s, and the machine then bills (14.2 compute units per hour for an A100) with no local session state. `colab sessions` lists it as `[?] <endpoint> | ...`, and `colab stop -s <name>` cannot reach it. `Colab.create_session` therefore lists the account's assignments before `colab new`. When `colab new` raises, for any reason, it lists them again, releases every `?` assignment whose endpoint was not in the first list, and re-raises the original error. An assignment that existed before the attempt is never released. Each release prints one line on standard error naming the endpoint. When the first or the second listing fails, one line on standard error names the endpoint check and the error, and the original error is still the one raised. An assignment is released by endpoint with `Client.unassign` of the Colab CLI, run as `uv tool run --from google-colab-cli python -c <script> <endpoint>` with the account's environment, because the CLI has no command for it. `Colab.orphans()` returns the endpoints of the `?` rows of `colab sessions` and `Colab.stop_orphan(endpoint)` releases one, so `letify stop --orphans` covers Colab as it covers Kaggle.

**Runtime tools.** A runtime whose rendezvous runs a Python program on the machine, Colab and Kaggle both, takes no remote installation for the SSH strategies. Target construction performs no remote installation. The shared account throughput floor rejects slow links.

**letify-link.** `link = "letify-link"`, or no `link` key, on a Colab account carries the worker channel over a letify-link session bootstrapped through `colab exec`, with a mailbox and a punch lead sized from the measured round trip. [Sidecar interface](#link-sidecar) item 8 states the rules.

**Rendezvous scheduling.** Provider `colab exec` commands, including TCP punch rendezvous, do not acquire the wake lock. The lock protects concurrent wakes sharing CLI session state; rendezvous is a separate operation whose agreed dial time cannot wait behind a wake's 120 second timeout. Wakes acquire the account lock without waiting. If another wake holds it, the daemon records `wake_skipped` with reason `account_busy`, logs the skip and waits 60 seconds before trying again. Successful acquisition still holds the lock through the wake command so two wakes cannot collide. An already running wake cannot hold a lock needed by a connection.

**Keep-alive supervision.** letify starts its own detached, standard library daemon after `colab new`, outside the short-lived CLI process. Startup succeeds only after the daemon records `keep_alive_started` in the account's `.config/colab-cli/history/<session>.jsonl` and acknowledges readiness within 10 seconds. Daemon standard error is retained beside that history as `<session>.letify.log`. It wakes the notebook kernel by executing `pass\n` via `colab exec -s <session>` every 60 seconds after success, and 5 seconds after failure. Each wake has a 120 second command timeout. 60 seconds sits well inside Colab's observed 22-minute idle reclamation threshold (under 5 percent of the idle window). At a measured `colab exec` round trip of 1.7 to 3.7 s, a 60-second period has a 2.8 to 6.2 percent duty cycle on the CLI path (1.7 / 60 s to 3.7 / 60 s), leaving over 93 percent of each period completely free, with negligible compute overhead on the VM. The account-level file lock at `.config/colab-cli/letify-wake.lock` serializes wakes only, as Rendezvous scheduling specifies. For every wake period, the daemon records what was sent and what returned: the command, its exit code, a short form of standard error, and duration in seconds into `<session>.jsonl` and `<session>.letify.log` with an ISO-8601 UTC timestamp. Session disposal logs in `letify/runtime/session.py` also record ISO-8601 UTC timestamps, allowing keep-alive execution records and session shutdowns to be compared side by side. A failed wake does not discard the runtime. When a Colab session is lost or fails during a call, `Colab.diagnose` checks whether the session is missing from `colab sessions` or if CLI output or history reports session loss (404/401). If so, it returns `ColabSessionReclaimed`, a `RuntimeLost` subclass whose message states unambiguously that the provider reclaimed the runtime rather than letify ending it. The daemon stops when the provider stops the session or the owning process disappears.

The Colab CLI package itself is unpinned; only `jupyter-kernel-client<1` is pinned. A CLI release change requires compatibility verification and is not part of this change.

Colab limits outbound UDP to roughly 200 packets per second, so rank 3 is expected to lose the probe there. It stays in the list because the common floor and ratio rules remove it without a provider-specific default.

**A floor rejection never picks something slower.** The floor refuses a slow link so a slow link is not used, which is only right when what happens instead is better. A provider whose fallback carries the session at a known rate reports it as `fallback_mib_per_s`, and then a link the floor rejected is still chosen when it beats that rate in both directions, with one line saying so: `letify: <alias>: kept <strategy> below the floor, because the fallback carries <rate> MiB/s`. Only a link that is slower than the fallback in a direction is given up, and a provider with no fallback keeps failing as [Link floor](#link-floor) describes.

Kaggle reports 2.0 MiB/s, measured on a live account sending 64 MiB over the kernel bridge, and an account overrides it with `fallback_mib_per_s`. Without this a live session refused a punched link at down 8.1 MiB/s for being under the 10 MiB/s floor and then carried 26 GB over the 2 MiB/s bridge instead, which is the opposite of what the floor is for. Taking the fallback is also never silent: the reason is printed, because a session that quietly changed channel is one nobody can account for.

A `channel = "exec"` entry skips the pipeline and uses the fallback directly. A Colab VM has no SSH server on the port letify splices to, so the rendezvous request asks the remote half to start one first. The remote half connects to `127.0.0.1:<ssh_port>`, and when no line starting with `SSH-` arrives within 3 s it installs `openssh-server` if `/usr/sbin/sshd` is missing, creates `/run/sshd`, runs `ssh-keygen -A` so the server has host keys, and starts `/usr/sbin/sshd -f /etc/ssh/sshd_config.letify -p <ssh_port> -o ListenAddress=127.0.0.1`. That file is the image's `/etc/ssh/sshd_config` with every `MaxStartups` line removed and `MaxStartups 64:30:128` as its first line, or that line alone when the image has no file. A Colab image's file sets `MaxStartups 1`, so the server dropped every connection that arrived while another was still authenticating, and a command-line `-o MaxStartups` does not override the file. Over `reverse_ssh` the transfer streams of a session arrive at once, so every one after the first ended with `Connection closed by 127.0.0.1 port <port>` and the call failed with `the worker exited before it was ready`. With the file, one 190.7 MiB blob crossed a reverse SSH link from a Colab CPU runtime in 5.4 s, 35.5 MiB/s. `ssh-keygen -A` creates only the keys that are missing, and it is needed because a Kaggle image ships `sshd` with no host key at all: the install step above is skipped since the package is already there, and a server with no host key accepts the connection and closes it before the banner, which the client reports as `Connection closed by 127.0.0.1 port <port>` with no reason. The port is explicit because a Colab image ships `sshd` configured for `127.0.0.1:2222`, so starting it with its own configuration leaves port 22 closed. An SSH server that already answers on the port is used as it is. Two strategies rendezvous at once on a Colab VM, so the check, the file write and the start run under an exclusive `flock` on `/run/letify-sshd.lock`, and the check is repeated once the lock is held, so a caller that waited finds the first caller's server and returns. The file is written to a temporary file in `/etc/ssh` and moved onto `sshd_config.letify` with `os.replace`, so a server reading it sees the old file or the whole new one. The request carries the account's public key, `key` with `.pub` appended, which the remote side adds to `authorized_keys`. An account with no `key`, or whose `.pub` file is missing, has nothing the VM could authorize, so its Colab rendezvous is unavailable with the reason `no key`: `tcp_punch` is skipped with that reason and the fallback carries the session. SSH over a punched link logs in as `root` unless `user` says otherwise.

A Colab VM keeps its GPU driver libraries in `/usr/lib64-nvidia`, and only the notebook kernel's own environment names that directory in `LD_LIBRARY_PATH`. A login shell does not, so a worker started over SSH finds no `libnvidia-ml.so` and no `libcuda.so`: `nvidia-smi` fails and `torch.cuda.is_available()` is false on a session that holds a GPU. Every command letify runs over a Colab link, the worker and the `check` command included, is therefore prefixed with `LD_LIBRARY_PATH=/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`, which keeps a path the machine already set. The `colab exec` fallback needs no prefix, because it runs inside the kernel.

The fallback has no persistent worker and starts one program per request through `OneShotChannel`. Bootstrap requests already allow 120 s, exceeding the measured 1.7 to 3.7 s `colab exec` round trip. A CLI `Timeout waiting for reply` failure names the session and `colab exec`, retains the command and standard error, and identifies a notebook kernel that is busy or not answering as a possible cause. A command timeout also names the requested limit. Neither error asserts that the runtime was reclaimed without separate evidence.

`colab exec` exits 0 when the program it ran raised, and writes the remote traceback to its standard error. A reply with a traceback on standard error and no result marker on standard output is therefore a failed program, and the fallback raises `RuntimeFailure` carrying that traceback as `stderr`, instead of discarding it and leaving the caller to report a program that ended without a value and empty output. Standard error without a traceback, or beside a result marker, is the program's own output and is not an error.

The fallback sends calls with `colab exec` and bulk data through the Jupyter contents API that the Colab runtime proxy exposes: uploads are split into parts sent in parallel, each part in chunked `PUT` requests, and downloads read `/files/<path>` in parallel parts. The contents API root is `/` on the VM, not `/content`.

The proxy URL and token are the session's `url` and `token` in `.config/colab-cli/sessions.json` under the account directory, where the Colab CLI records them when `colab new` creates the session. A session that file does not name raises `RuntimeFailure` naming the file. Every request carries the token as the `colab-runtime-proxy-token` query parameter and the `X-Colab-Runtime-Proxy-Token` header, with `authuser=0`, as the CLI does.

An upload of a file to `<path>` sends parts of 32 MiB, eight at a time, each to `<path>.letify-part-<n>`. Eight is the most parallel parts [measured](NETWORK.md#colabs-own-paths), and it was the fastest in both directions. A part is sent as base64 chunks of 8 MiB: chunk `1` creates the file, later chunks append, and the last chunk of a part of more than one chunk is numbered `-1`. One `colab exec` program then joins the parts into `<path>` in order, removes them, and unpacks the archive when the request asks for it. A download reads the file's size from the contents model with `content=0`, then reads `/files/<path>` with `Range` requests of 32 MiB, eight at a time. `put_file`, `get_file` and `pack_dir` on the fallback channel use this path; `pack_dir` packs into a temporary file under `<workspace root>/tmp` with `colab exec` first. Any other status than 2xx raises `RuntimeFailure` naming the path and the status.

## Configuration

> Accounts live in the home file, project defaults live in the repository file, secrets live in neither.

letify keeps its state in two `.letify` directories. `~/.letify/` belongs to the machine and is never in a repository. `<project>/.letify/` belongs to the repository and is committed.

| Path | Holds |
|---|---|
| `~/.letify/config.toml` | Every account this machine has: kind and connection details, never a secret |
| `~/.letify/accounts/<alias>/` | That account's credentials and provider state, one directory per alias, owner only |
| `<project>/.letify/config.toml` | Project defaults, and the aliases of the accounts the project uses |

The project directory is `.letify/` in the working directory. `Launcher(config=...)` and `--config` name another `.letify` directory, or a `config.toml` directly.

### The two files <!-- id: two-files -->

> The home file is the set of accounts this machine has. The project file chooses from it and may override it. An account the project does not name is not available in that project.

An account in `~/.letify` is available in a project in exactly three cases:

1. **The project file names it.** A table with the same alias, even an empty one, is enough: `[colab_pro]` on its own makes the home account `colab_pro` available with all of its settings.
2. **The home entry is global.** `global = true` in the home entry makes the account available in every project, including one with no `.letify` at all. It is how an account meant for everything, such as a personal Colab, avoids being named in every repository.
3. **It is `local`.** The local machine is always available and never needs a declaration.

Every other home account does not exist as far as that project is concerned: `let.providers.<alias>` raises `UnknownProvider`, it is absent from `let.providers.aliases`, and `let.providers.any` never resolves to it.

When the project file names an account, its fields override the home entry's field by field. Fields the project does not set come from the home entry, including `kind`. A project table that sets `kind` itself is a complete declaration and needs no home entry, which is how an account with no connection details, such as a second `local`, is declared in the repository. A project table with no `kind` whose alias the home file does not have is a configuration error naming `letify login`, because there is nothing to take the kind from.

`global` is read from the home file only. A project cannot make an account global, because a repository deciding what every other repository on the machine can reach is the wrong direction.

An alias must be a Python identifier, because providers are reached by attribute access. `any`, `devices` and `active` are reserved. Declaration order sets the priority for `let.providers.any`.

A credential never appears in either `config.toml`. A field such as `access_token` is resolved in this order: the environment variable named by `access_token_env`, then the file `access_token` in `~/.letify/accounts/<alias>/`, then a literal value, which is accepted only so a home entry can carry a non secret default. A credential file is created with owner only permissions where the platform has them. Provider tools that keep their own login, the Colab CLI and the Modal SDK, keep it in the same account directory rather than in their usual location, which is what lets two accounts of one provider exist on one machine.

The OS keyring is not used. Reading it needs a package in the user's environment, and the provider tools that matter already store their tokens as files, so one mechanism covers every provider.

```toml
[colab_a]
kind = "colab"
account = "someone@example.com"

# Which accelerators this account can get, and how many at once. Colab assigns the device
# itself, so there are no indices to name.
[colab_a.devices]
G4 = { count = 2 }
T4 = { count = 2 }

[lab_a100]
kind = "shell"
address = "gpu.lab.example.edu"
user = "researcher"
key = "~/.ssh/id_ed25519"
persistent = true
workspace = "/workspace/researcher/letify"   # this server allows writes under /workspace only

# Eight cards in the box, four of them ours. letify takes only those of these four that are
# actually free when a session starts, so a card a colleague is computing on is skipped.
[lab_a100.devices]
A100 = { indices = "0-3" }

[elice_a100]
kind = "elice"
zone_id = "00000000-0000-0000-0000-000000000000"
price_type = "spot"            # ondemand by default; the machine letify-elice-a100-spot is created on first use
access_token_env = "ELICE_ACCESS_TOKEN"
```

The older `gpus = ["A100", "H100"]` list still works and means one of each, with letify choosing no indices. `devices` is what an entry uses once a count or an index range matters.

### Workspace root <!-- id: workspace-root -->

> Everything letify writes on a remote machine lives under one directory per account, the workspace root. An account sets it with `workspace`; otherwise its kind decides.

A machine sets rules on where an account may write. A department GPU server may allow writes only under `/workspace`, a Modal sandbox loses its disk when it ends while a Modal volume persists, and a Colab VM is discarded after the session. So the root is a property of one account on one machine.

`workspace = "<path>"` is set on an account entry in `~/.letify/config.toml`. The path starts with `/` or `~`, and `~` is expanded on the runtime, not on the local machine. Any other value raises `ConfigError` naming the account. A `workspace` field in a project `.letify/config.toml` raises `ConfigError` saying that it belongs in the home file, because a repository cannot know the rules of each machine its users reach.

When `workspace` is not set, the root is:

| Kind | Workspace root |
|---|---|
| `shell`, `tunnel`, `elice` | `~/.letify-runtime` |
| `colab` | `/content/letify` |
| `modal` | `/letify`, where a Modal volume named `<app>-workspace` is mounted in every sandbox, so the root persists across sandboxes |
| `local` | not used. A volume materialized on `local` without `mount` lands under `~/.letify/runtime` on this machine |

A `modal` account with `workspace` set mounts the same volume at that path instead, when the path starts with `/`.

Everything letify writes on the runtime is under the root:

| Path | Holds |
|---|---|
| `<workspace root>/project/<env key>` | the project files `uv sync` reads, and the `.venv` it builds, except on `modal`, as Environment on the sandbox disk describes |
| `<workspace root>/project/.<digest>.tar.gz` | an environment archive while it is unpacked, removed once the `.venv` starts |
| `<workspace root>/uv-cache` | uv's package cache, on every provider, as uv cache describes |
| `<workspace root>/uv-python` | the Python interpreters uv downloads to match `Env.python` when the environment is not archived, as uv cache describes |
| `<project directory>/.letify-python` | managed Python interpreters included in an ephemeral environment archive, unless `Env.vars` sets their directory |
| `<workspace root>/uv-tool` | tool environments `uv tool run` builds, as uv cache describes |
| `<workspace root>/uv-bin` | the `uv` binary itself, installed here when none is already on `PATH`, as uv on the runtime describes |
| `<workspace root>/volumes/<volume name>` | a volume's materialized blobs and project data |
| `<workspace root>/blobs` | argument blobs on a persistent provider, as Argument blobs on a persistent disk describes |
| `<workspace root>/data` | the file blob cache and the per-call data directories of Project data |
| `<workspace root>/tmp` | temporary files, including the archive `pack_dir` builds on a one-shot channel; `TMPDIR` points here |
| `<workspace root>/bin/uv` | the uv binary installed when missing on the runtime, as uv on the runtime describes |

The worker's working directory is the root, so a relative path in user code resolves under it.

### Declared filesystem paths <!-- id: declared-paths -->

> letify writes exclusively to declared directories: locally under `~/.letify` or the directory `LETIFY_HOME` names, and on runtimes within the designated workspace root, with explicit documented exceptions for system SSH and daemon runtime directories.

Every path letify creates or writes is declared here. The system temporary directory (/tmp, /var/tmp, or tempfile.gettempdir()) is never used, locally or on a runtime.

#### Local machine

Local filesystem modifications are consolidated under the single root `~/.letify`. The declared local paths are listed below, written relative to `~/.letify`:

`LETIFY_HOME`, when set and non-empty, replaces `~/.letify` as the root of every local path in the table below, and `~` in it is expanded. A relative value raises `ConfigError` naming the value and saying it must be absolute, because a root that moves with the working directory would split one machine's state across directories. Unset or empty means `~/.letify`. `LETIFY_CONFIG` moves only the config file and wins over `LETIFY_HOME` for that file. The fallbacks that read `~/.cache/letify/...` apply only when `LETIFY_HOME` is unset, because a moved root is a separate letify state and does not read the default one's caches. With both `LETIFY_HOME` and `XDG_RUNTIME_DIR` set, the SSH control directory is `$XDG_RUNTIME_DIR/letify-<h>`, where `<h>` is the first 8 hex characters of the SHA-256 of the resolved root, so two roots on one machine never share multiplexed connections and the socket path stays short. The Local provider workspace follows the root. Messages that tell a person which file to edit name the path in use.

| Path | Purpose | Movable by |
|---|---|---|
| `~/.letify/config.toml` | Machine configuration declaring accounts and global providers | `LETIFY_CONFIG` environment variable (the file only), `LETIFY_HOME`, or project `.letify/config.toml` |
| `~/.letify/accounts/<alias>/` | Account credentials and secrets (mode 0700 directory, mode 0600 files). Holds secret files only: `token.json`, `modal.toml`, `eci.yaml`, `cookie`, `access_token`, `username`, `notebook_id`, `known_hosts`, `link.json`, `password`. Never contains CLI cache directories or python packages | `LETIFY_HOME` |
| `~/.letify/tools/<tool>/<version>/` | Installed standalone binaries (`eci`). Older versions under `~/.letify/tools/<tool>/` are automatically pruned on install | `LETIFY_HOME` |
| `~/.letify/cache/digests.json` | Local project file digest cache. Falls back to reading `~/.cache/letify/digests.json` if it exists from an earlier install | `LETIFY_HOME` |
| `~/.letify/cache/storage/<name>` | Filesystem storage backend root for store `<name>`. Falls back to reading `~/.cache/letify/<name>` if it exists | `LETIFY_HOME` |
| `~/.letify/cache/tools/<alias>/` | Redirected `HOME` and `USERPROFILE` for provider CLIs (`colab`, `kaggle`). Mode 0700. Keeps CLI temporary files, packages, and `.config/` out of the credential directory. The CLI finds its token via a symbolic link pointing to `~/.letify/accounts/<alias>/token.json` (or copy fallback on systems without symlink support) | `LETIFY_HOME` |
| `~/.letify/tmp/` | Temporary directory for ephemeral keys during reverse SSH negotiation and adapter stderr files. Mode 0700 | `LETIFY_HOME` |
| `~/.letify/ssh/` | OpenSSH multiplexing control sockets (`ControlPath`). Mode 0700 | `XDG_RUNTIME_DIR` (moved to `$XDG_RUNTIME_DIR/letify`), `LETIFY_HOME` (with `XDG_RUNTIME_DIR`: `$XDG_RUNTIME_DIR/letify-<h>`; without it: `$LETIFY_HOME/ssh`) |
| `~/.letify/runs/` | One record `<run id>.json` per running call and one control socket `<pid>.sock` per owning process, as [Controlling a running call](#run-control) and [Taking over a running call](#run-takeover) describe. Mode 0700 directory, mode 0600 records | `LETIFY_HOME` |
| `~/.letify/runtime/` | Local provider workspace root for calls and local volumes. Holds `data/blobs`, `data/calls`, `tmp`. Falls back to reading `~/.letify-runtime` if it exists | `LETIFY_HOME` |

**Documented local exceptions:**

1. `~/.ssh/id_letify` and `~/.ssh/id_letify.pub`: Default SSH key pair for authenticating to remote instances. Moved by `--key` or `key = ...`. Unavoidable because OpenSSH client commands require a key file, and keeping it in `~/.ssh` ensures it is shared across accounts and preserved across `letify logout`.
2. `~/.ssh/authorized_keys`: Authorized keys line installed during reverse SSH rendezvous and purged on session teardown. Unavoidable because OpenSSH server authenticates incoming reverse SSH connections through this file.
3. `<project>/.venv/bin/<tool>` and `<project>/.venv/bin/.letify-<tool>`: Symlink or launcher for external tools linked into the active project environment.
4. `<project>/typings/letify_providers.pyi`: Generated type stub for editor completion. Moved by `typings = ...` or disabled by `LETIFY_STUBS=0`.

#### Remote runtime

Every remote write is constrained to the designated workspace root (`~/.letify-runtime` by default, or configured via `--workspace` on the account):

| Path | Purpose | Movable by |
|---|---|---|
| `<workspace root>/tmp` | Remote temporary directory (`TMPDIR` points here) | account `workspace` setting |
| `<workspace root>/data/blobs` | Content-addressed data cache for streaming datasets | account `workspace` setting |
| `<workspace root>/data/calls` | Ephemeral call serialization buffers | account `workspace` setting |
| `<workspace root>/project/<env key>` | Project files and virtual environment (`.venv`) | account `workspace` setting |
| `<workspace root>/uv-cache` | Cache for `uv sync` on persistent providers | account `workspace` setting |
| `<workspace root>/bin/uv` | Standalone `uv` binary installed when missing on the runtime | account `workspace` setting |
| `<workspace root>/volumes/<name>` | Materialized volume blobs and data | account `workspace` setting |
| `<workspace root>/blobs` | Argument blobs on persistent providers | account `workspace` setting |
| `<workspace root>/modules` | Shipped module sources placed on the runtime and added to sys.path | account `workspace` setting |
| `<workspace root>/tmp/letify-<hex>` | Ephemeral reverse SSH key directory on remote instance | account `workspace` setting |
| `<workspace root>/.letify/run-<run id>.sock` | The second door of a running call, mode 0600 in a mode 0700 directory, removed when the call's reply has been delivered. [Taking over a running call](#run-takeover) | account `workspace` setting |

**Documented remote exceptions:**

1. `~/.ssh/authorized_keys`: Holds `id_letify.pub` on the remote instance. Unavoidable because the SSH daemon requires an authorized key to accept SSH connections.
2. `/run/sshd`: Privilege separation directory created when starting `sshd` on ephemeral containers. Unavoidable because OpenSSH daemon refuses to start without `/run/sshd`.

#### Compatibility fallback duration

Where paths have moved (`~/.cache/letify/digests.json`, `~/.cache/letify/<name>`, `~/.letify-runtime`, `account_directory/.config/colab-cli/token.json`), letify continues to read from the old location if it already exists. This fallback is maintained across minor releases until letify version 2.0.0.

### Generated provider types

> Loading the configuration writes a type stub that names this project's accounts and their accelerators, so an editor completes `let.providers.colab_pro.G4` and flags a misspelled alias.

Aliases live in `.letify/config.toml`, not in code, so a type checker cannot know them. `Launcher()` therefore writes `letify_providers.pyi` describing the accounts this project can use under the two file rule above. `Launcher.providers` is typed as `letify_providers.ProvidersView`, and letify ships a `letify_providers` module whose `ProvidersView` is the plain `Providers`, so a project with no generated file keeps exactly today's types.

The file is written the way the rest of the project's Python is: two blank lines before every class, as PEP 8 asks for a top level definition, because a reader opens this file to see what an alias offers and one blank line runs the classes together.

Each alias becomes a class named after it in CamelCase, `colab_pro` as `ColabPro` and `lab_a100` as `LabA100`, subclassing the provider class of its kind. A name that is a Python keyword gets `Provider` appended, and a name two aliases would share gets a number appended in declaration order. The class declares one `Instance` attribute per accelerator the account offers, and `ProvidersView` declares one attribute per alias. Where the accelerators are known, the class declares no fallback attribute lookup, so a misspelled accelerator is a type error; where they are not, attribute access stays typed as `Instance`.

Accelerators are taken from what can be known without a network call: the entry's `devices` table or `gpus` list, or the provider's fixed list for Colab and Modal, or this machine's own cards for `local`. Writing the stub never connects to a machine or an API. An alias whose provider cannot be built is typed as the plain `Provider`.

The file goes in a `typings` directory at the project root, which is Pyright's and Pylance's default stub path. The project root is the nearest directory upward from the working directory that holds a `pyproject.toml`, or the working directory when there is none. `[tool.letify] typings = "<path>"` in that `pyproject.toml` moves it, relative to the root, and the type checker's stub path has to point at the same place. `typings = false` turns generation off, and so does the environment variable `LETIFY_STUBS=0`.

The file is rewritten only when its content would change, so loading the configuration does not touch it on every run. `letify stubs` writes it on demand. It reflects one machine's `~/.letify/`, so it belongs in the project's `.gitignore`.

### Logging in

> One command writes the account to the home file and a reference to it in the project file, so a repository names the accounts it needs without holding any of them.

`letify login <kind> [alias]` declares one account. It writes two entries in two files, because the two files answer different questions.

`~/.letify/config.toml` gets the account: the address, the user, the key path, the zone, whatever that kind of provider needs to connect. It belongs to the machine and is never in a repository, so it is where a connection detail may live. A credential the login collects goes to `~/.letify/accounts/<alias>/`, created with owner only permissions where the platform has them.

Every kind except `local` takes `--workspace PATH`, which writes `workspace` to the account. `letify login shell` and `letify login tunnel` also ask for it, after the BatchMode key check and before devices are detected, with the kind's default in brackets: `Workspace root on <address> [~/.letify-runtime]: `. A blank answer, or `--no-input` without `--workspace`, takes the default and writes no field. The chosen path is then checked over the same BatchMode SSH options: `mkdir -p` on the path, then a write and removal of the probe file `<path>/.letify-probe`, as the account's own user, so a path that needs root fails. A failure writes nothing to either file and raises `LoginError` naming the path, the machine and the error the command printed. A password account has no BatchMode connection, so its workspace is recorded without the check. `colab`, `modal` and `elice` record `--workspace` without a remote check, because there is no machine to reach at login.

An account that is already in the home file is checked again only when `--workspace` is given. Nothing else about it is asked for, because the common second use is another repository naming an account that was set up once.

`--replace` is how a credential is renewed. It runs the kind's whole login flow again for an alias that already exists, asks for the credentials the kind takes, reusing an existing Kaggle `access_token` when `--key` is omitted, and rewrites the account and its credential files once every check passes. Nothing is written when a check fails, so a refused credential leaves the working account alone. A credential cannot expire into a dead end: a Kaggle cookie that Kaggle stopped accepting, a rotated API token or a replaced SSH key is renewed with the same command that declared it. Without `--replace` an existing alias is left untouched and the command says that `--replace` is what renews it. The check then runs with the connection details the home file holds, and the field is written when it passes.

`letify check <alias>` on a `shell`, `tunnel`, `colab` or `elice` account runs the same probe on the account's workspace root in the command that confirms the machine answers, and prints `workspace <path>: writable` or `workspace <path>: not writable: <error>`.

The project's `.letify/config.toml` gets the alias as an empty table, `[colab_pro]`. Nothing else, because everything else is either a secret or a detail of one person's machine, and naming the alias is what makes the account available in the project. That table is what makes the repository self describing: a teammate who clones it can run `letify login` for the aliases it names and nothing else has to be explained. A named alias the home file does not declare is a configuration error naming the command that fixes it.

An account that is already in the home file is not asked for again. `letify login lab` in a second repository writes only the reference, which is the common case: the account was set up once and every project since then just needs to name it.

`letify logout <alias>` removes the account from `~/.letify/config.toml` and deletes `~/.letify/accounts/<alias>/` with everything in it. It leaves the project reference alone, because the repository still needs that account; what changed is only that this machine no longer has it.

`letify login colab <alias>` signs in to Colab itself. It runs `colab sessions` through `uv tool run --python 3.13 --from google-colab-cli colab`, with `HOME` set to `~/.letify/cache/tools/<alias>/`. The CLI writes its configuration and cache into this redirected directory, and its token lands at `token.json` in `~/.letify/accounts/<alias>/`, linked from `.config/colab-cli/token.json` in the cache home via a symbolic link. Every later Colab command runs with the same redirected `HOME`, keeping the account directory reserved for secrets only. uv's cache, Python installs and tools stay pinned to the real home, so a changed `HOME` downloads nothing again. A sign in that exits non zero writes nothing.

After the sign in succeeds, the Colab login records `key`, the SSH private key whose public half the Colab rendezvous installs on each runtime at connect time, as described under [Colab](#colab-transport). The key is `--key` when given, and `~/.ssh/id_letify` otherwise, the same key a `shell` login generates. The key lives under `~/.ssh` rather than in the account directory because it is not a Colab credential: it authorizes only the throwaway VM, and `letify logout` must not delete a key other accounts use. A missing key is generated as an ed25519 pair with no passphrase. An existing key is used as it is and never regenerated. A Colab account already in the home file with no `key` is the one exception to not being asked for again: `letify login colab <alias>` ensures the key the same way and adds `key` to the entry, leaving its other fields alone, without signing in again.

`letify login modal <alias>` signs in to Modal itself. It first asks for an optional Modal profile, which names the Modal workspace to sign in to. It then runs `modal token new` through `uv tool run --python 3.12 --with "modal>=1.0,<2" --from modal modal`, with `MODAL_CONFIG_PATH` set to `~/.letify/accounts/<alias>/modal.toml` and, when a profile was given, `--profile <profile>`. The profile is written as `profile`, because `workspace` is the workspace root. Modal's command prints a link and waits for the browser approval, so `modal` never has to be on `PATH` or in the project's environment. The token lands in the account directory, and the adapter reads it from there. A sign in that exits non zero, or exits zero without writing `modal.toml`, writes nothing to either `config.toml` and removes a `modal.toml` the attempt created.

`letify login elice <alias>` checks the access token with `eci` before it writes anything, and needs no machine to exist. Every `eci` command runs as [Elice machines](#elice-machines) describes. The steps run in this order, and a failure at any step writes nothing: no `config.toml` entry and no file in the account directory.

1. `eci` must be found as Elice machines describes. Otherwise a terminal is asked whether to install it, and without a terminal `LoginError` carries the install command.
2. The token comes from `--token`, or else from a hidden prompt, `Elice access token: `. `--no-input` without `--token` refuses.
3. `eci zone list --format json`. `endpoint` is `--endpoint` or `https://portal.elice.cloud/api`. A non zero exit fails the login with `LoginError`, whose message starts with `Elice refused the access token`.
4. The zone is `--zone-id`. Without it, a terminal is shown the listed zones, one numbered line each, `1. <name> (<id>)`, and asked `Elice zone [1-<n>]: `. A blank answer takes the only zone when there is exactly one. An answer that is not a listed number is refused and asked again. `--no-input` without `--zone-id` refuses, and so does an empty list.
5. `eci config verify` with that zone. A non zero exit fails the login with `LoginError` naming its output.
6. The machine is `--machine-id` when given. Otherwise `eci compute vm list --format json` is read. With no machines listed, nothing is asked and no machine is recorded, and the login prints `Elice lists no machine; letify creates one on first use.` With machines listed, a terminal is shown them as `1. <name> (<id>)` followed by `<n+1>. Create a new machine with letify`, and asked `Elice machine [1-<n+1>]: `. A listed machine is recorded as `machine_id`; the last choice records none. `--no-input` without `--machine-id` records none.
7. `price_type` is `--price-type` and is written only when given.
8. `organization` is `--organization`, or else the `name_short` of `eci org info --format json`. It is written only when one of them gives a value.
9. `billing_endpoint` is `--billing-endpoint`, or else a terminal is asked `Elice billing API base URL (blank to skip): `. It is written only when given.
10. `key` is `--key` or `~/.ssh/id_letify`, generated as for Colab when missing.
11. The token is written to `~/.letify/accounts/<alias>/access_token` with mode 0600.

The account is written with `kind = "elice"`, `zone_id`, `key`, `machine_id` and `price_type` when chosen, and `endpoint` only when it is not the default.

`letify login tunnel <alias> --connect <token>` declares a machine behind NAT. The token is the one `letify agent serve` prints (prefix `letify-agent2:`). Without `--connect`, a terminal is asked `Token printed by 'letify agent serve': `, and `--no-input` refuses. A token without the prefix is refused, and a Tailcat token from the removed `letify client shell connect` is refused by name with the migration. A failure at any step writes nothing to either file and raises `LoginError` whose message starts with `tunnel login failed at <step>: `.

The login runs these steps and uses no ssh key and no ssh server:

1. `token`: the token is decoded and its expiry checked, as [Agent and pairing](#link-agent) item 8 says.
2. `pairing`: the node is paired as item 3 says.
3. `session`: one letify-link session to the agent is opened with the account just paired, under the [Link floor](#link-floor). A session that cannot be opened fails the login, because every later step and every call needs it.
4. `workspace`: the workspace root is chosen as for `shell` and checked over the session's `exec` stream. `exec` runs as the agent's user, so it needs no key.
5. `devices`: the GPUs are recorded as Recording devices at login describes, with `nvidia-smi` run over the same `exec` stream. A failure here never fails the login.

The session is closed when the login ends. The account is written with `kind = "tunnel"`, `agent`, `signal`, `workspace` when it is not the default, and the `devices` table. It has no `address`, `user`, `port` or `key`. The ssh server of the agent machine is reached only when the user asks for it, through `Tunnel.ssh_forward()` ([Sidecar interface](#link-sidecar) item 11), and nothing in letify needs it.

`letify login kaggle <alias>` declares a Kaggle account from the browser session cookie of a logged-in kaggle.com tab. The cookie is `--cookie`, a file it names, or with a terminal it is asked for with hidden input as `Kaggle cookie (from a logged-in kaggle.com tab): `, and `--no-input` without `--cookie` refuses. It is checked for shape (it must carry `ka_sessionid`, `CLIENT-TOKEN` and `XSRF-TOKEN`) and expiry (from the `CLIENT-TOKEN` `exp` claim) before any network call, then proven with `users.UsersService/GetCurrentUser`, which returns the account only for a real session. Nothing is written until the check passes. The cookie is stored at `~/.letify/accounts/<alias>/cookie` with mode 0600, and it never appears in `config.toml` or in output.

Login also requires the verbatim `KGAT_` API token and the notebook owner username, as described in "Kaggle". They are stored in `access_token` and `username` beside `cookie`, with owner-only permissions. There is no manually registered session URL. The internal endpoints that mint the Jupyter proxy token treat an API key as anonymous, so only the cookie's web session can start a session and reach its proxy.

The home entry is `kind = "kaggle"`, plus `workspace` when `--workspace` is given.

Credentials never enter either `config.toml`. A token goes to a file in the account directory. An SSH password is never stored at all, which the next section explains.

### Recording devices at login <!-- id: login-records-devices -->

> `letify login shell` and `letify login tunnel` ask the machine for its GPUs once, right after the key is confirmed, and write the ones the user chose to `[<alias>.devices]` in `~/.letify/config.toml`.

Detection happens at login and not at first use, for two reasons. The generated provider types read the `devices` table without a network call, so an editor completes the accelerator names only once the table exists. And on a shared machine the table is where the user says which cards are theirs, so asking at login is what makes the first session use those cards and no others.

1. After the key is confirmed with `BatchMode=yes`, the same SSH connection options run `nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader` once. A password account has no BatchMode check to follow, so it is not detected.
2. Each name is normalized with the accelerator name normalizer, and the cards are grouped by that name with their physical indices kept.
3. With a terminal, each group is shown as one line, `A100: 4 cards, indices 0-3 (80 GB each)`, and the user is asked `Indices letify may use for A100 [0-3]: `. A blank answer takes every card found. An answer takes the forms the inventory takes, `0-3` or `0,1,6`. An answer naming an index that was not found, or that cannot be read, is refused with the reason and asked again.
4. With `--no-input`, `--indices NAME=SPEC` chooses the indices for one name and may be repeated. A name without the option gets every card found. An option naming an accelerator that was not found, or an index that was not found, fails the login with nothing written.
5. The result is written as `[<alias>.devices]` with one `NAME = { indices = "..." }` line per name, through the same textual writer as the account, so every other table and comment in the file stays as it was. A contiguous choice is written as a range, `"0-3"`, and any other choice as a list, `"0,1,6"`.
6. When `nvidia-smi` is missing, exits non zero, or lists no GPU, the login still succeeds. Nothing is recorded, a note says why, and the accelerators are discovered on first access.
7. An account already in the home file is not detected again. `--detect-devices` asks the machine again with the connection details the home file holds, shows what it found, and replaces the table after the user confirms with `y`. With `--no-input` the flag itself is the confirmation. When nothing is found, the existing table is left alone.
8. After a table is written, the provider types are regenerated as `Launcher()` does, so completion picks up the names at once.

`letify logout <alias>` removes `[<alias>.devices]` together with `[<alias>]`, because a devices table without its account would declare an account with no kind.

### SSH authentication

> Key authentication, because the call path is non-interactive. A password is accepted once, to install the key, and then discarded.

letify opens sessions with `ssh -o BatchMode=yes`. That is not a preference: a session is started by the pool, in the background, possibly long after the call that needed it, so there is nobody present to answer a password prompt. A transport that requires interaction cannot carry a pooled session.

So `letify login shell` sets up key authentication and treats the password as a one-time input:

1. If the configured key does not exist, an ed25519 key is generated at `~/.ssh/id_letify` with no passphrase, because a passphrase would put the prompt back.
2. The public key is appended to the machine's `~/.ssh/authorized_keys`, over one interactive SSH connection that asks for the password in the terminal.
3. The password is used by that one command and then dropped. It is not written to a file or to the environment.
4. The connection is confirmed with `BatchMode=yes`, which proves the key works before the alias is declared rather than at the first call.
5. The machine's GPUs are detected over that confirmed connection, as described under Recording devices at login.

Every SSH command letify builds also carries `-o ControlMaster=auto`, `-o ControlPersist=60` and `-o ControlPath=<control directory>/<tag>-%C`, so the worker channel, the busy card check and every later command to the same machine share one authenticated connection, instead of paying about 0.24 s for a new one each. The worker channel's ssh and every transfer stream's ssh are the exception: `sshopts.unshared` removes the three options and puts `-o ControlMaster=no -o ControlPath=none` after the program, so each runs as its own connection. A detached master has no standard error and writes no `-E` file, so a client of it that loses the connection exits 255 and prints nothing; a connection of its own prints the cause. A command over a punched link (`PunchedLink`) carries none of the three options, because its local forwarding port is new for every command, so no two commands could share a connection and each would leave a master holding a punched socket for 60 s. On Windows, where OpenSSH does not implement connection multiplexing, the three options are left out and each command opens its own connection.

Control sockets live in a designated directory checked before use, constrained by the Unix domain socket path limit of 108 bytes on Linux and 104 bytes on macOS, including the terminating byte:

- The control directory is `$XDG_RUNTIME_DIR/letify` when `XDG_RUNTIME_DIR` is set, and `~/.letify/ssh` otherwise. It is created with mode 0700. The system temporary directory (/tmp) is never used.
- Before use, the directory is checked with `lstat`: it must be a directory, not a symbolic link, owned by the current user, and have no group or other permission bits. Any other state raises `ConfigError` and no SSH command is built.
- `<tag>` is the first 8 hex digits of the SHA-256 of the account alias, so accounts that reach the same machine keep separate connections. `%C` expands to 40 hex digits.
- The length checked is the path with `%C` expanded, plus the 17 bytes OpenSSH appends to name the temporary socket while it binds. If that reaches the platform limit, the three options are left out for that command and it opens its own connection. Every command also carries `-o Ciphers=^aes128-gcm@openssh.com,chacha20-poly1305@openssh.com`, which puts those two ciphers first in the client's default list, so a server that offers neither still connects. Compression stays off.

One other approach is not the default. `sshpass` feeds a stored password to each connection, which needs the password kept somewhere and exposes it in the process arguments of every call. `sshpass` is available as `auth = "password"` for a machine whose administrator forbids key authentication, reading the password from `~/.letify/accounts/<alias>/password`, and it refuses on Windows, where the tool does not exist.

### What each kind asks for

> Where a vendor owns the credential format, letify runs the vendor's own sign in and points it at the account directory.

| Kind | Written to the home file | Credential |
|---|---|---|
| `shell` | address, user, port, key path, `workspace` when it is not the default, and the `devices` table the machine reported | an SSH key, installed by `login`; no password stored |
| `tunnel` | `agent` and `signal` from the token `letify agent serve` printed, `workspace` when it is not the default, and the `devices` table | the account's node key `link.key`, paired with the agent |
| `elice` | endpoint when not the default, zone, key path, and `machine_id`, `price_type` and `workspace` when given | access token in `~/.letify/accounts/<alias>/access_token`; the generated machine password in `machine_password` once letify launches a machine |
| `colab` | account email, `workspace` when given | the Colab CLI's token, written by its own sign in under `~/.letify/accounts/<alias>/` |
| `modal` | `profile` and `workspace`, each when given | Modal's token, written by `modal token new` to `~/.letify/accounts/<alias>/modal.toml` |
| `kaggle` | `workspace` when given | the browser session cookie in `~/.letify/accounts/<alias>/cookie`, the verbatim CLI token in `access_token`, and the notebook owner in `username` |
| `local` | nothing | none; this machine needs no declaration |

For `colab` and `modal`, letify runs the vendor's sign in through uv and does not parse or refresh the token. The vendor's client reads and refreshes it from the account directory.

## PyTorch forwarding

> `host="local"` runs the user's PyTorch code here and executes its operators on the runtime's GPU, through PyTorch's own `__torch_dispatch__` extension point.

Six modules, all in `letify/remoting/device/`:

| Module | Holds |
|---|---|
| `tensor.py` | `RemoteTensor`, the local stand-in for a tensor on the runtime, and operator dispatch |
| `cuda.py` | The mapping of `"cuda"` onto the runtime's device and the `torch.cuda` functions letify provides |
| `client.py` | The operator queue, handles, synchronization and error reporting |
| `trace.py` | Step capture: the trace, detection, and matching a repetition against a step |
| `frames.py` | The `Transport` interface, its stream implementation and its channel implementation |
| `executor.py` | The worker that runs operators and steps on real tensors keyed by handle |

`frames.py` and `executor.py` import the standard library, `wire.py` and PyTorch only, because their source is sent to the runtime ahead of the executor start, where letify may be absent or older.

### Dispatch mechanism <!-- id: dispatch-mechanism -->

> A `RemoteTensor` is a wrapper subclass made with `torch.Tensor._make_wrapper_subclass` on the `meta` device, holding a handle to a tensor on the runtime and a local meta tensor.

The meta tensor carries shape, dtype, strides and storage offset, so every operator's output metadata is computed locally by running the same ATen operator on the meta tensors. Shape inference therefore never waits for the runtime.

PrivateUse1 is not used. On torch 2.5.1 a wrapper tensor on a device renamed through `torch.utils.rename_privateuse1_backend` aborts the process in autograd, because no device guard can be registered from Python. On torch 2.14.0 `torch.utils.backend_registration._setup_privateuseone_for_python_backend` registers one, and backward still fails an internal assert in the autograd engine's device queues. A wrapper subclass reporting `cuda` aborts the same way on a CPU build. The meta wrapper runs forward and backward on both versions. The probe is in the pull request.

The `meta` device is an implementation detail. The `TorchFunctionMode` of [Mapping cuda](#mapping-cuda) answers `device` as `cuda:0`, `is_cuda` as `True` and `get_device()` as `0` for a `RemoteTensor`, which is what code written for CUDA reads. `RemoteTensor` disables its own `__torch_function__`, so a tensor method enters Python once, in the mode, instead of twice.

#### Tensor subclasses <!-- id: forwarding-tensor-subclasses -->

> A wrapper tensor subclass whose inner tensors are `RemoteTensor`s, such as a torchao quantized weight, is created on the `meta` device and reads as `cuda:0`, so its own `__torch_dispatch__` runs here and each operator on its inner tensors is forwarded.

While forwarding is active, `torch.Tensor._make_wrapper_subclass` is replaced. A call naming a CUDA device, which is what a subclass reads from a `RemoteTensor`'s `device`, makes the wrapper on `meta` instead, and `cuda:N` with `N` other than 0 raises `UnsupportedMode`. So a wrapper built while the mapping answers `cuda:0` and one built inside a `__torch_dispatch__`, where it answers `meta`, are on the same device, and `return_and_correct_aliasing` can alias their storage. The function is restored when forwarding ends and undone in a forked child.

For a tensor on `meta` whose type is neither `torch.Tensor` nor `RemoteTensor` and whose `__tensor_flatten__` names at least one `RemoteTensor`, the `TorchFunctionMode` of [Mapping cuda](#mapping-cuda) answers `device`, `is_cuda`, `is_meta` and `get_device()` as it does for a `RemoteTensor`. A tensor on `meta` holding no `RemoteTensor` keeps PyTorch's answers, so a model built on the `meta` device is still on `meta`.

Autograd runs locally. Backward operators and optimizer steps reach `__torch_dispatch__` like forward ones, so they are queued and executed on the runtime the same way. A tensor that requires grad on the runtime never exists: the runtime holds values only.

Inferred metadata is cached per operator. Every `RemoteTensor` carries its signature, the shape, strides, storage offset and dtype, and builds its meta tensor only when an inference needs one. One pass over an operator's arguments reads three things:

| Part | Holds |
|---|---|
| structure | the overload, the shape, strides and dtype of every tensor argument, the type of every `int` and `float` argument, and the value of every other argument |
| offsets | the storage offset of every tensor argument, in order |
| scalars | the values of the `int` and `float` arguments, in order |
| handles | the handles of the `RemoteTensor` arguments, in order |

A batch slice taken at a new position each step changes only its offset, so it keeps its structure. The metadata key is the structure plus the offsets and the scalars, except that a float argument of a `_foreach_` operator is left out, because an optimizer passes per step values such as bias corrections there and they never change output metadata. The offsets are left out too for an operator none of whose schema returns carries alias information, because such an operator returns new tensors whose metadata does not depend on where its inputs start in their storage. A batch at a new position therefore reuses the metadata of `addmm`, `mm` or `mse_loss` inferred at an earlier position, and only its view operators, such as `slice` and `t`, are inferred again. A hit builds the outputs with `_make_wrapper_subclass` from the recorded signatures and returns an input where the first inference returned that input, so a training step that repeats its operators runs each meta kernel once. An operator whose arguments include a value that cannot be a key, such as a generator, is inferred every time.

While forwarding is active, `RemoteTensor` is added to every `_foreach_supported_types` list PyTorch keeps, which in 2.5 is one in `torch.optim.optimizer` and one in `torch.utils._foreach_utils`, so an optimizer that picks its foreach path for CUDA tensors picks it here too and a step issues one operator per tensor list instead of one per parameter. A PyTorch without such a list keeps the per parameter path.

`aten.detach` and `aten.alias` are recognized before the arguments are read, and produce a new `RemoteTensor` sharing the same handle, with no operator sent. An in-place operator, or one writing to `out=`, returns the input it wrote to. Every other operator output gets a new handle.

An in-place operator that changes the view metadata of the input it returns, such as `as_strided_`, which the composite `adaptive_avg_pool2d` calls to give a `channels_last` result `channels_last` strides, is mirrored on that input's wrapper: its signature, and the wrapper's own shape, strides and storage offset, take the meta result's values before the operator returns. Only that wrapper changes, as in PyTorch, and other `RemoteTensor`s sharing its handle keep their metadata. The metadata cache records the new signature, so a cache hit and a replayed step apply the same change. Memory formats need nothing else: strides are part of every signature, so a `channels_last` tensor keeps its strides through inference and the runtime computes on tensors with the same strides.

A plain CPU tensor passed to an operator travels with it as a buffer and is a CPU tensor on the runtime, so a zero-dimensional CPU scalar mixes with device tensors as it does in PyTorch. A CPU tensor larger than 4 KiB flushes the queue immediately after its operator, so a later write to it in this process cannot change what the runtime received.

When the meta operator raises, the operator is sent at once and executed on the runtime, and the reply carries its output metadata. That covers data-dependent shapes such as `nonzero` and `masked_select`, and reports a genuine error with the runtime's own message.

### Kernel selection <!-- id: forwarding-kernel-selection -->

> `batch_norm` and `scaled_dot_product_attention` on a `RemoteTensor` run the kernel the runtime's own CUDA dispatch chooses, not the one a meta tensor chooses.

PyTorch picks the kernel for these two functions from the device when it dispatches. A meta tensor gets `native_batch_norm` and math attention. A CUDA tensor gets cuDNN batch norm, and flash, memory-efficient or cuDNN attention depending on shape, dtype and card. Those kernels give different values and use different memory.

When the executor's hello reports a CUDA device, the `TorchFunctionMode` of [Mapping cuda](#mapping-cuda) asks the executor which backend applies, with a `letify.kernel` request, once per distinct signature, and caches the answer in the client. A signature is the function and, for every tensor argument, its shape, strides, dtype and whether it is None, plus `training` and `eps` for batch norm and `dropout_p`, `is_causal`, `scale` and `enable_gqa` for attention. The executor answers by calling `torch._C._select_batch_norm_backend` or `torch._fused_sdp_choice` on empty tensors of that signature on its own device. A PyTorch without the selector answers `Native` or `MATH`.

Attention with `enable_gqa`, and flash attention for a head dimension that is not a multiple of 8, keep the ordinary path, because PyTorch reshapes or pads those before its fused kernel.

The mode then calls the chosen ATen operator directly: `aten.cudnn_batch_norm` for `Cudnn`, and `aten._scaled_dot_product_flash_attention`, `aten._scaled_dot_product_efficient_attention` or `aten._scaled_dot_product_cudnn_attention` for the attention backends. Each of them has a meta kernel that infers its outputs and an autograd formula that records its backward, so it is dispatched and forwarded like any other operator. The function returns the operator's first output, the normalized or attended tensor, and `cudnn_batch_norm` updates the running statistics in place as `batch_norm` does.

The ordinary path applies when the executor's device is CPU, when the runtime answers `Native` or math attention, or when an argument is not a `RemoteTensor`.

### Mapping cuda <!-- id: mapping-cuda -->

> Code written with `"cuda"`, `.cuda()` and `torch.cuda.is_available()` runs unchanged under `host="local"`.

While the declared function runs, a `TorchFunctionMode` rewrites a CUDA device in the `device` keyword of any torch function, and the positional device of `Tensor.to` and `Tensor.cuda`, to the runtime's device. A `cuda:N` with `N` other than 0 raises `UnsupportedMode`, because one session forwards to one device. A factory call, such as `torch.randn(..., device="cuda")`, runs on the runtime and its values are generated there.

`Module.cuda()` and `Module.to("cuda")` work, because they call `Tensor.cuda` and `Tensor.to` for each parameter. Assigning `tensor.data` between two `RemoteTensor`s moves the handle with the metadata.

These `torch.cuda` functions are replaced while the function runs, and restored afterwards:

| Function | Behaviour |
|---|---|
| `is_available()`, `is_initialized()` | `True` |
| `init()` | Nothing |
| `device_count()` | `1` |
| `current_device()` | `0` |
| `set_device(d)`, `device(d)` | Accepted for device 0, `UnsupportedMode` otherwise |
| `get_device_name(d=None)` | The runtime's device name |
| `get_device_properties(d=None)` | An object with the runtime's device `name`, `major`, `minor` and `total_memory` in bytes, read from the executor's hello |
| `get_device_capability(d=None)` | `(major, minor)` of the runtime's device, from the same hello, `(0, 0)` for a CPU executor |
| `is_current_stream_capturing()` | `False`, because a CUDA graph cannot be captured under `host="local"` |
| `synchronize(d=None)` | Flushes the queue and waits for the runtime, which surfaces a pending error |
| `manual_seed(s)`, `manual_seed_all(s)` | Seeds the runtime's generator for its device |
| `memory_allocated(d=None)`, `max_memory_allocated(d=None)`, `memory_reserved(d=None)`, `max_memory_reserved(d=None)`, `memory_cached(d=None)`, `max_memory_cached(d=None)`, `memory_stats(d=None)`, `mem_get_info(d=None)` | The runtime's value for its device, one round trip. A CPU executor answers `0`, `{}` and `(0, 0)` |
| `reset_peak_memory_stats(d=None)`, `reset_max_memory_allocated(d=None)`, `reset_max_memory_cached(d=None)`, `reset_accumulated_memory_stats(d=None)` | Resets the runtime's counters for its device, one round trip |
| `empty_cache()` | Queued and executed on the runtime |

`Stream`, `Event`, `current_stream`, `stream`, `CUDAGraph`, `graph`, `get_rng_state` and `set_rng_state` raise `UnsupportedMode` naming the function, because a stream, an event, a graph or a generator state lives in the runtime's process and has no local counterpart here. Every other `torch.cuda` attribute is PyTorch's own and behaves as it does on a machine without CUDA.

No replaced function initializes CUDA in this process. A CUDA build of PyTorch on a machine with no NVIDIA driver raises `CUDA driver version is insufficient` from any call that does, and a training loop makes such calls without naming them: `Adam.step()` and `AdamW.step()` call `is_current_stream_capturing()`, and `torch.cuda.is_bf16_supported()`, which `autocast` reads for `bfloat16`, calls `get_device_properties()`.

A process forked while forwarding is active, such as a `DataLoader` worker, starts with the mapping undone: `torch.cuda` holds PyTorch's own functions, the device rewrite is off and `current_client()` is None, so the worker's `torch.manual_seed` and its CPU tensors stay in that process. The client refuses to send from a process other than the one that connected it, raising `RuntimeLost` naming the fork, because the channel it would write to belongs to the parent.

### Pinned memory <!-- id: forwarding-pinned-memory -->

> Under `host="local"`, pinning host memory is a copy into ordinary memory that reports itself as pinned, so `DataLoader(pin_memory=True)` runs unchanged and never initializes CUDA in this process.

Pinned memory exists so the CUDA driver can copy to the device asynchronously. No driver runs in this process, and an upload is already asynchronous, as [Transfers](#forwarding-transfers) describes, so pinning has nothing to speed up. While forwarding is active:

| Function | Behaviour |
|---|---|
| `Tensor.pin_memory(device=None)` | A copy of the tensor in ordinary CPU memory, with the same shape, strides, dtype and values. A tensor that already reports itself pinned is returned as it is |
| `Tensor.is_pinned(device=None)` | `True` for a tensor `pin_memory` returned, and PyTorch's own answer for any other tensor, which is `False` without a driver |
| `torch.accelerator.is_available()` | `True` |
| `torch.accelerator.current_device_index()` | `0` |
| `torch.accelerator.set_device_index(i)`, `torch.accelerator.set_device_idx(i)` | Accepted for device 0, `UnsupportedMode` otherwise |

The two `Tensor` methods are replaced on the class and the `torch.accelerator` functions on the module, not in the `TorchFunctionMode`, because the `DataLoader` pins in a thread of its own, where the mode is not active. They are restored when forwarding ends, and undone in a forked process as the rest of the mapping is. A pinned tensor uploaded with `non_blocking=True` takes the same queued, asynchronous path as any other upload.

### Compilation <!-- id: forwarding-compile -->

> Under `host="local"`, `torch.compile` returns the function or module it is given, unchanged. When step compilation is enabled it also asks the runtime to compile each captured step with Inductor, so the same Python code gets fused kernels without a CUDA driver in this process. Step compilation is off by default.

**Switch.** Step compilation is enabled by the environment variable `LETIFY_COMPILE_STEPS` when it is set, else by `compile_steps = true` at the top level of `~/.letify/config.toml`, else it is off. For the variable, `1`, `true`, `yes` and `on` enable it and `0`, `false`, `no` and `off` disable it, in any case; any other value disables it. The client reads the switch once, when it is created, as it does `auto_fetch`. The default is off because it measured no gain: on a Colab T4, 15.0 ms per step eager against 16.0 ms compiled, because under `host="local"` the step time is bound by the client's dispatch, not by the runtime GPU.

**Client.** Inductor cannot run here: before tracing it creates a CUDA tensor in this process to set up a device context, which needs a driver this process does not have. Dynamo with any backend also traces into `RemoteTensor` dispatch, which is letify's own Python. So while forwarding is active, `torch.compile(model, ...)` with any arguments returns `model` itself, and `torch.compile(...)` used as a decorator factory returns a decorator that returns the function itself. `Module.compile(...)` does nothing else. `torch.compile` and `Module.compile` are restored when forwarding ends and undone in a forked process, as the rest of the mapping is.

While step compilation is off, `torch.compile` and `Module.compile` send nothing, the executor replays every step as [Step capture](#forwarding-step-capture) describes, and the first call in a process emits a `UserWarning` naming `host="local"`, saying that the model runs eagerly, and naming `LETIFY_COMPILE_STEPS=1` and `compile_steps = true` as the way to compile captured steps on the runtime. While it is on, the first call in a session that does not pass `disable=True` and has the default `backend` sends the request `letify.compile` with its `mode` and `options`, `None` and `{}` when absent. A later call in the session sends nothing. The first such call in a process also emits a `UserWarning` naming `host="local"` and saying that compilation happens on the runtime per captured step. Until the request arrives, and when nobody calls `torch.compile`, the runtime replays every step as [Step capture](#forwarding-step-capture) describes, unchanged.

**Compiled segments.** Once compilation is enabled, the worker compiles a segment of a step: the operators `start` to `stop - 1` of one step entry. A segment is identified by `(step, start, stop)`, so a partial entry is its own segment. Its compiled function returns every tensor that some entry of the segment kept, and an entry stores only the ones in its own `keep`; an entry whose `keep` has an offset not yet returned is another variant. A segment that has any of these stays eager for the rest of the session: an operator whose name contains a random-number token (`rand`, `dropout`, `bernoulli`, `normal`, `multinomial`, `uniform`, `exponential`, `random`), because Inductor draws from its own generator; a compilation failure; or a fifth variant of its step.

- **Sightings.** The first entry of a segment runs eagerly and records its scalars. On the second, a scalar slot whose value differs from the first and whose type is `int` or `float` is varying, and every other slot is constant. The second entry also starts the compilation, and runs eagerly.
- **Function.** The compiled function takes, in this order, the distinct tensors the segment reads that it does not create (the entry's `externals` and the handles created before `start`, each tensor once however often it is read), the CPU tensors the segment reads as blobs, and one 0-d CPU tensor for each varying scalar, `float64` for a float and `int64` for an int. It replays the operators exactly as the **Worker** paragraph of [Step capture](#forwarding-step-capture) does, over a table of its own, reading a varying scalar with `aten._local_scalar_dense` so that an optimizer's learning rate or bias correction is a runtime value, not a constant. It returns the survivors: the tensors the segment creates that are in `keep` or not released inside the segment, in creation order. An in-place update of an input is written back to that input.
- **Tracing.** The function is traced with `make_fx` in its symbolic mode over fake inputs of the observed shapes, and compiled with `torch._inductor.compile_fx.compile_fx` against fake inputs of static shapes. Inductor's `keep_output_stride` keeps its default.
- **Background.** Tracing and compiling run in a thread of the worker. Until the compiled function is ready, entries of the segment run eagerly.
- **Guard.** An entry runs compiled when its constant scalars equal those compiled in, the pattern of repeated tensors among the inputs is the same, every input has the shape, strides, dtype and device compiled in, and no two inputs share storage. Otherwise it runs eagerly. A mismatch of the constants, the pattern or the inputs starts a new compilation of the segment with the changed scalar slots varying, which is another variant. A step has at most 4 variants in the session.
- **Run.** A compiled entry stores each survivor that is in its `keep` or not released inside the segment under its handle, `first handle` plus its offset, drops the handles created before `start` that the eager replay would release, and creates no other handle.

**Mode and options.** `options` is applied as `torch._inductor.config.patch(options)` around the compilation, so a key Inductor does not know is a compilation failure. `mode="max-autotune"` and `mode="max-autotune-no-cudagraphs"` set `max_autotune`. Every other mode, `"reduce-overhead"` included, compiles as the default mode does, because the worker does not use CUDA graphs.

**Failure.** A compilation that fails marks the segment eager and queues a note `letify: step <step> could not be compiled: <reason>; it runs eagerly`. The note travels with the next reply and the client prints it on standard error once. A compiled entry that raises while running is reported as [Failure semantics](#forwarding-failure) describes, naming `compiled step <step>`, the segment is marked eager, and the entry is not run again.

**Request.** `letify.compile_stats` with `wait` true joins the compilations in progress, then returns counters: `compiled`, the successful compilations; `failed`, the failed ones; `runs`, the entries that ran compiled; `eager`, the segments marked eager.

`torch.cuda.get_rng_state` and `torch.cuda.set_rng_state` stay refused, so code that saves and restores the generator state names the gap instead of silently restoring a state that is not the runtime's.

### Autocast <!-- id: forwarding-autocast -->

> Inside `torch.autocast("cuda")`, an operator on a `RemoteTensor` gets the argument casts CUDA autocast gives it, so a mixed precision loop computes in the same dtypes as on the runtime's own GPU.

A `RemoteTensor` lives on the `meta` device, so PyTorch's own CUDA autocast, a dispatch key on CUDA tensors, never sees it. The `TorchFunctionMode` of [Mapping cuda](#mapping-cuda) applies the casts instead, above autograd as autocast does, so each cast is recorded as a differentiable `to(dtype)` and gradients reach the float32 parameters in float32.

While `torch.is_autocast_enabled("cuda")` is true, a torch function named in one of three lists casts its floating point `RemoteTensor` arguments, top level or one list level down, other than `float64` ones, and then runs with autocast's casts applied. The lists follow PyTorch's CUDA autocast policy and are matched by the function's name:

| Policy | Cast | Functions |
|---|---|---|
| lower precision | to `torch.get_autocast_dtype("cuda")` | `conv1d`, `conv2d`, `conv3d`, `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d`, `conv_tbc`, `prelu`, `addmm`, `addmv`, `addr`, `matmul`, `__matmul__`, `__rmatmul__`, `einsum`, `mm`, `mv`, `linear`, `bmm`, `baddbmm`, `addbmm`, `chain_matmul`, `multi_dot`, `scaled_dot_product_attention`, `lstm_cell`, `gru_cell`, `rnn_tanh_cell`, `rnn_relu_cell` |
| float32 | to `float32` | `acos`, `asin`, `cosh`, `erfinv`, `exp`, `expm1`, `log`, `log10`, `log2`, `log1p`, `reciprocal`, `rsqrt`, `sinh`, `tan`, `pow`, `__pow__`, `softplus`, `layer_norm`, `group_norm`, `norm`, `cosine_similarity`, `poisson_nll_loss`, `cosine_embedding_loss`, `nll_loss`, `hinge_embedding_loss`, `kl_div`, `l1_loss`, `smooth_l1_loss`, `huber_loss`, `mse_loss`, `margin_ranking_loss`, `multilabel_margin_loss`, `soft_margin_loss`, `triplet_margin_loss`, `multi_margin_loss`, `binary_cross_entropy_with_logits`, `dist`, `pdist`, `cdist`, `renorm`, `logsumexp`, `softmax`, `log_softmax`, `sum`, `prod`, `cumsum`, `cumprod` |
| widest | to the widest floating dtype among those arguments | `addcdiv`, `addcmul`, `atan2`, `bilinear`, `cross`, `dot`, `vdot`, `grid_sample`, `index_put`, `scatter_add`, `tensordot`, `cat`, `stack` |

`cross_entropy` with class index targets and no label smoothing runs as CUDA's `cross_entropy_loss` does: `log_softmax` in its input's dtype, then `nll_loss` with that result cast to float32. With probability targets or label smoothing, its input is cast to float32.

Every other function runs with its arguments as they are. A cast is not cached: a parameter used twice in one region is cast twice, which gives the same values as autocast's weight cache. `GradScaler` is PyTorch's own and is not covered.

### The device worker <!-- id: device-worker -->

> One executor per session, running in a thread of the session's call worker, executing ATen operators on tensors keyed by integer handle.

The call worker already runs the interpreter the session built: the project `.venv` from [Building the environment on a runtime](#remote-uv-sync) on a remote machine, the account's `python` where one is named, and this interpreter on `Local`. It already sees only the session's cards, because `CUDA_VISIBLE_DEVICES` is set in its environment before any code imports a CUDA library. The client starts the executor with a `device` request naming `cuda` where the instance has a GPU and `cpu` otherwise, so the same executor is exercised on a machine without one. The request's source is `wire.py`, `frames.py` and `executor.py`, executed once per worker process. From then on the executor's messages travel on the call worker's channel as [Transport](#forwarding-transport) describes, so a session keeps one connection to the account.

`connect` starts an executor as a process of its own instead, with the command `python -u -c <stub>`, where the stub reads a length-prefixed source from standard input and executes it, as [Channels](#channels) describes for the call worker. Standard output then carries frames only: that process moves Python's `sys.stdout` onto standard error before executing anything. The test suite uses it to reach the executor without a session.

The worker's first message names its device, the device name, and its PyTorch version. The client refuses a worker whose PyTorch major.minor differs from its own, because ATen operator schemas change between minor versions.

An operator is named by its overload, such as `aten.addmm.default`, and resolved on the runtime through `torch.ops` once per name.

### Operator templates <!-- id: forwarding-templates -->

> Each distinct operator structure is described to the worker once, and every later call of it travels as a template number with its handles, scalars and blobs.

The client numbers structures, as [Dispatch mechanism](#dispatch-mechanism) defines them, from 1 in the order they are first dispatched. A structure's first use puts its definition in the batch ahead of the entry that uses it: the overload name and the argument layout, where each tensor argument is a handle position, each `int` or `float` a scalar position, each CPU tensor a blob position, and every other value is kept as it is. An eager entry is `(template, handles, scalars, blobs, outputs, want)`, where `outputs` holds a new handle for each tensor output and None for an output that is one of the inputs.

The worker turns each definition into one generated Python function that builds the positional and keyword arguments from the three lists, so an entry is executed with one call to build its arguments and one to run the operator. Requests such as a fetch, a seed or a memory query keep their `letify.` names.

### Batching and synchronization <!-- id: forwarding-batching -->

> Operators are queued locally and sent without waiting. Only a read of a value waits for the runtime.

The queue is sent when it holds 256 entries, when its oldest entry has waited 2 ms, or at a synchronization. A send never waits for a reply.

The dispatching thread appends an entry without taking a lock. When the queue is due, the dispatching thread pickles the batch and hands the bytes to a sender thread, which writes them. A full pipe or SSH buffer therefore blocks the sender thread, never the step, and the dispatching thread holds the GIL only for the pickling. A synchronization is the exception: its batch is written by the waiting thread itself when no earlier batch is still queued for or being written by the sender thread, because that thread waits for the reply anyway and handing the batch over costs a thread wake per read. A background thread sends only a queue that nothing has been added to for 50 ms, so operators do not wait behind idle time between steps, and it never sends the unfinished part of a captured step, which [Step capture](#forwarding-step-capture) leaves to the dispatching thread.

A synchronization is one round trip. These synchronize: `Tensor.item()`, `tolist()`, `cpu()` and `to("cpu")` without `non_blocking=True`, `bool()`, `int()` and `float()` of a tensor, which includes control flow on a tensor value, `repr()` and `str()` of a tensor, copying a device tensor into a CPU tensor, an operator whose meta inference raised, the `torch.cuda` queries in [Mapping cuda](#mapping-cuda), `torch.cuda.synchronize()`, and the end of the declared function.

With `auto_fetch` on, `Tensor.item()` and `tolist()` do not synchronize. They return a deferred value, as [Deferred value reads](#forwarding-auto-deferred) describes. `bool()`, `int()` and `float()` of a tensor still synchronize.

A read of one tensor's value sends only what that value depends on when that can be decided from the queue alone. When no repetition of a captured step is unfinished, if the tensor was created by a queued eager entry and no entry after it writes to an argument, the entries up to and including that one are sent with the read, and the rest stay queued in order. If the tensor was created before the queue and no queued entry writes to an argument, the read is sent alone. An operator writes to an argument when its schema marks one as written, which covers in-place operators, `out=` and the running statistics of batch norm. Otherwise the whole queue, the unfinished part of a captured step included, is sent with the read. `torch.cuda.synchronize()` and the end of the declared function always send everything.

The client counts operators, queued entries, batches, round trips, released handles, metadata cache hits, templates, captured steps, replayed operators and fallbacks, and `Client.queued` is the number of entries not yet sent, so ops per round trip and synchronizations per step are read from the session rather than estimated. An operator is counted when it is dispatched, not when its batch is sent, and a replayed operator counts as an operator too. `letify.remoting.device.current_client()` returns the client of the innermost active forwarding, or None outside one, so code inside a `host="local"` function reads `current_client().stats`.

### Reads without waiting <!-- id: forwarding-async-reads -->

> A copy to the host with `non_blocking=True`, and `await letify.fetch(tensor)`, queue the read and return at once. The value is waited for only where it is used.

`Tensor.to("cpu", non_blocking=True)` and `host.copy_(device_tensor, non_blocking=True)` of the same shape return a CPU tensor at once, with the shape and dtype the eager copy has, and queue a fetch entry. The fetch reads the device tensor at its place in the operator order, so a later in-place operator does not change it. Nothing is sent and nothing waits.

Until the fetch's reply is applied, the CPU tensor is unfilled. A torch function called while forwarding is active with an unfilled tensor among its arguments, or one list level down, first waits for that tensor: the queue up to and including its fetch is sent, and replies are read until that fetch's reply is applied. That covers `item()`, `tolist()`, `numpy()`, `repr()`, indexing and arithmetic. Reading metadata, which is `shape`, `dtype`, `device`, `ndim`, `is_cuda`, `requires_grad`, `size()`, `dim()`, `numel()`, `stride()`, `element_size()` and `len()`, does not wait. Access that is not a torch function, such as the buffer of an array `numpy()` returned before the reply, does not wait.

A batch that holds fetch entries asks for one reply, which carries every fetch in the batch in queue order. Replies are read in the order their batches were sent, by the thread that needs one, so a synchronization applies every earlier fetch reply before its own. `torch.cuda.synchronize()` and the end of the declared function therefore fill every unfilled tensor. A synchronization's batch is written by the waiting thread only when no earlier reply is still unread, as well as no batch queued for the sender thread. When 1024 replies are unread, the next non-blocking read first reads the oldest.

`letify.fetch(tensor)` is the form for `async def` code. It queues the same fetch when called and returns an awaitable resolving to the CPU tensor, equal to `tensor.cpu()`. Awaiting it waits in a thread from `asyncio.to_thread`, so the event loop keeps running, and `asyncio.gather` over several fetches waits for all of them. Given a tensor that is not on the runtime, it resolves to `tensor.detach().cpu()` with no round trip. An `async def` declared with `host="local"` runs its coroutine to completion with `asyncio.run` in the thread its call runs in.

A fetch skipped because an earlier operator failed raises `RemoteError` where its tensor is used or its awaitable is awaited. A failure carried by a reply that no synchronization waits for is kept, and the next synchronization raises it.

### Deferred value reads <!-- id: forwarding-auto-deferred -->

> A single value read on a forwarded tensor returns a deferred value instead of waiting. The read is queued as `letify.fetch` queues one, and the value is waited for where it is used.

A training loop that logs `loss.item()` every step pays one round trip per step for a number it only prints. Under `host="local"` that read is deferred by default, so the user gets the behaviour of `letify.fetch` without writing it.

**The methods replaced.** While forwarding is active and `auto_fetch` is on, two torch functions on a `RemoteTensor` queue a fetch and return a deferred value: `Tensor.item()` and `Tensor.tolist()`. Nothing else is replaced.

`float(tensor)`, `int(tensor)` and `bool(tensor)` synchronize, and so do `Tensor.__index__`, `numpy()`, `repr()`, `str()`, `cpu()` and `to("cpu")` without `non_blocking=True`, as [Batching and synchronization](#forwarding-batching) says. Each of them has to hand back a value letify cannot follow. CPython raises `TypeError` when `__float__` returns anything but a `float` and when `__int__` returns anything but an `int`, so those two conversions cannot be deferred at all. `bool()` decides control flow, `__index__` selects memory, and the other four hand out a buffer or a formatted string. `loss.item()` is the read a training loop repeats, so deferring it is what removes the round trip per step.

The fetch is queued exactly as `letify.fetch` queues one, through the same `read_later` path, so it reads the tensor at its place in the operator order and a later in-place operator does not change it. The deferred value holds the pending read and the conversion to apply to the filled CPU tensor: `item()` and `float()` give a Python float or int, `int()` gives an int, `tolist()` gives a list.

**Where it resolves.** Resolving waits for that one read only, through the same `Client.wait` a non-blocking copy uses, and never for the whole queue. A deferred value resolves when anything asks for the value it stands for:

| Kind of use | Examples |
|---|---|
| Arithmetic and comparison | `+`, `-`, `*`, `/`, `//`, `%`, `**`, `-x`, `abs`, `<`, `<=`, `==`, `!=`, `>`, `>=` |
| Conversion | `float()`, `int()`, `bool()`, `__index__`, `complex()`, `round()`, `math` functions, which call `__float__` |
| Text | `str()`, `repr()`, `format()`, an f-string, `%` formatting |
| Container and iteration | `len()`, `iter()`, indexing, `in` |
| Leaving the process | pickling, `torch.save`, `copy`, `numpy` array construction |
| Any other attribute | anything not in the small set below |

Only `__class__`, `__slots__` and the deferred value's own `resolved` property are answered without waiting. Anything else resolves first, so a value that reaches a place letify cannot follow is a real `float`, `int` or `list` by the time it gets there. A C extension argument resolves through `__float__` or `__index__`, `numpy` through `__array__`, and pickling through `__reduce__`, which pickles the resolved value and never the deferred object.

A deferred value is not an instance of `float` or `int`. A library that checks the type instead of converting, such as `json.dump`, raises `TypeError` rather than writing something that is not the number.

**Where everything resolves.** `torch.cuda.synchronize()`, the end of the declared function and `letify.fetch` resolve every pending read, as [Reads without waiting](#forwarding-async-reads) already says of unfilled tensors. The value a `host="local"` call returns is walked before the call returns, through lists, tuples, sets, dictionaries and dataclasses, and every deferred value in it is resolved, so a deferred value never leaves the call and never reaches a checkpoint.

**The setting.** `auto_fetch = false` on the account entry turns the replacement off, and `LETIFY_AUTO_FETCH` in the environment overrides the account entry, with `0`, `false` and `no` meaning off. With it off, `item()`, `tolist()`, `int()` and `float()` synchronize as before, and `letify.fetch` still defers, because it is the explicit form and is not a default.

**What is reported.** The client counts `auto_deferred`, the reads deferred by this replacement, and `resolved_early`, those whose value was asked for before its reply had arrived, so each one cost a wait. A `host="local"` call that deferred at least one read prints one line on standard error at its end, `letify: deferred N value reads, M resolved early`. A workload that gains nothing shows `M` equal to `N`.

### Step capture <!-- id: forwarding-step-capture -->

> A sequence of operators that repeats is registered with the worker once as a step, and each later repetition is queued as one entry naming the step and carrying only its handles, scalars and blobs.

A step is what a training loop repeats: forward, backward and the optimizer update. Backward and foreach optimizer operators reach `__torch_dispatch__` like forward ones, so they are traced and replayed the same way, and nothing about autograd or the optimizer is special cased. The local side of a replayed operator is unchanged: its outputs are built from the metadata cache, so autograd sees the same tensors it sees eagerly.

**Trace.** Every eagerly dispatched operator appends a trace key, its template number and its output layout, and a record of its input handles and new output handles. Scalars and blobs are not in the trace key, so the bias corrections an optimizer passes and the bounds of a batch slice vary without breaking a repetition. Requests are not traced and do not break the trace. An operator run at once because its meta inference raised ends the trace, and tracing starts again after it.

**Detection.** When an operator's trace key occurred earlier at a distance `P` of at least 8 and at most 4096 operators, and the last `P` trace keys equal the `P` before them, both windows are wired: each tensor argument becomes the offset of its handle among the handles its window creates, or `external` when the window did not create it. The handles a window creates must be one consecutive range. When the two wirings are equal, the last `P` operators are a step. A step is therefore registered after it has run eagerly twice in a row. A step records, for each operator, its template, the signatures of its outputs, and for each tensor argument either the offset of its handle among the handles the repetition creates or `external`. Its definition goes into the next batch. A step equal to one already registered keeps that number.

**Replay.** After a step is registered, each dispatched operator is compared with the step's next one. It matches when its template is the same, its output signatures from the metadata cache are the same, and each tensor argument was created at the expected offset in this repetition, or before this repetition began where the step expects `external`. A matching operator builds its outputs as eager dispatch does, taking handles from the same counter, so a repetition's new handles are one consecutive range, and it adds its external handles, scalars and blobs to the repetition. Nothing is queued per operator. When the last operator matches, one entry `(step, first handle, start, stop, externals, scalars, blobs, keep)` is queued, with `keep` filled in when the entry is taken into a batch as **Early release** describes, and the next repetition begins with the next operator.

**Position readers.** The first time an operator matches at a step position, the client generates a Python function for that position from its arguments, unless an argument is a plain CPU or meta tensor. The function checks, without building the structure, that the overload is the same object, and that the arguments have the same count, container types and lengths, keyword names, tensor shapes, strides and dtypes, `int` and `float` types, and other values. It returns the tensor arguments, the scalars and the metadata key's offsets and scalars. A later operator at that position that passes the checks, and whose first tensor belongs to the same client, takes the position's recorded metadata when its key is the recorded one and the metadata cache entry for its key otherwise. It is then matched as **Replay** describes. A failed check or a cache miss sends the operator down the full path, which matches or falls back as above, so the entries queued and the values are the same with and without the reader.

**Fallback.** An operator that does not match ends the repetition. The operators matched so far are queued as an entry with `stop` at the mismatch, and the mismatching operator is dispatched eagerly and starts a new trace. A shape that changes mid-run, a different operator, an argument from a different producer, and an inference that raises are all mismatches. The runtime has executed nothing of the repetition before its entry arrives, so a fallback runs every operator exactly once, in dispatch order, and values are the same as eager.

**Partial sends.** A synchronization during a repetition, and a matched operator carrying a CPU tensor larger than 4 KiB, queue the repetition so far as an entry and send the queue; the repetition then continues with `start` at the next operator and the same first handle. A handle created in a repetition and released before its entry is queued stays in the release list until the entry is queued.

**Early release.** A tensor a repetition creates is released on the runtime right after the last operator of the step that reads it, when nothing else can read it, rather than with the release list after the whole step. When a step is registered, the client and the worker both compute each created handle's release position from the wiring: the last position whose operator takes that offset as an argument, or the position that created it when no later operator of the step reads it. A step entry carries `keep`, the offsets whose release position lies in `start` to `stop - 1` and that must not be released early. The client computes `keep` when it takes the entry into a batch: an offset is kept when a `RemoteTensor` still names its handle, which is when its handle has not been released locally, or when an entry after it in that batch, an entry left in the queue, or the unfinished repetition reads the handle. A saved tensor autograd holds for backward is named by a `RemoteTensor`, so it is released only after the backward operator that reads it. A tensor the loop keeps across steps, such as the loss or a gradient, is kept, and released by the release list as before.

**Worker.** The worker executes operators `start` to `stop - 1` of the step in order, reading an argument's handle as `first handle + offset` or from `externals`, and stores each new output under the next handle counted from `first handle`. After each operator it drops the handles whose release position is that operator, other than those in `keep`, from its table. Each operator is the same call an eager entry makes, so a failure is recorded and reported as [Failure semantics](#forwarding-failure) describes, naming the operator. When compilation is enabled, a segment may run as one compiled function, as [Compilation](#forwarding-compile) describes. The worker does not use CUDA graphs, because the handles bound to a step, such as the batch, change between repetitions and a graph needs fixed input memory.

### Handles <!-- id: forwarding-handles -->

> The client assigns handles, so creating a tensor needs no reply, and a dropped tensor's handle is released with the next batch.

A handle is an integer from a per-session counter. `RemoteTensor`s that share a handle, through `detach` or an in-place result, share one reference object, and when the last of them is collected its handle is appended to a release list. The list travels in the next batch, and a batch is sent early when it reaches 4096 handles. The worker applies each release of a batch right after the last entry of that batch that reads the handle, as an argument of an eager entry, an external of a step entry or the tensor of a fetch, and before the batch's first entry when no entry of the batch reads it. An operator queued before its input was collected can travel in the same batch as that input's release, and still finds the input, while memory a collected tensor held is returned before the batch's later operators allocate.

A release never reaches the worker ahead of an operator that uses the handle. A batch takes the release list before it takes entries from the queue, so every entry dispatched before a handle was collected is in that batch or an earlier one. A batch carries no releases when it leaves entries in the queue, as a read that sends only its dependencies does, or while a repetition has matched operators not yet queued, whose externals are not in the queue. Those releases stay in the list for a later batch. This holds whichever thread sends the batch: the dispatching thread, the idle sender, or a collection that runs mid-step.

### Transfers <!-- id: forwarding-transfers -->

> A copy to the device and a copy to the host travel as out-of-band binary buffers, with no base64 and no copy beyond the one the kernel makes.

A copy to the device returns before its bytes are written. `Tensor.cuda()`, `Tensor.to("cuda")` and a factory call with a CPU tensor argument queue their entry and hand it to the sender thread, and only a read of a value that depends on the entry waits for the bytes. The runtime receives the CPU tensor's values as they were at the call, not at the write, so a CPU tensor larger than 4 KiB is sent as a private copy of its bytes made at the call, blocking or not. The client does not ask whether the memory is pinned, because that query can initialize CUDA in this process, and the copy costs memory speed against a link about 100 times slower.

A contiguous CPU tensor, or its private copy, is sent as a view of its memory, taken through `ctypes` from its data pointer, so no NumPy is needed. A non-contiguous one is made contiguous first. On the runtime the buffer is received into a `bytearray` and wrapped with `torch.frombuffer`. A copy to the host is made contiguous on the runtime, copied to CPU memory, sent as a view of that memory, received into a `bytearray` and wrapped with `torch.frombuffer`.

### Upload cache <!-- id: forwarding-upload-cache -->

> A CPU tensor whose bytes the executor already holds travels as its digest, so a batch repeated across epochs, a fixed tensor sent every step and reloaded weights cross the link once.

The client hashes each CPU tensor argument of at least 64 KiB with BLAKE3 when its batch is flushed, which is at the call for an upload because an entry carrying such a tensor flushes the queue. Tensors of 1 MiB or more are hashed with BLAKE3's automatic multithreading. The key is the 32-byte digest together with the byte length.

The executor keeps the received bytes of recent uploads in a least recently used table bounded by `UPLOAD_CACHE_BYTES`, 1 GiB. The client keeps a mirror of that table holding only keys and lengths. Both apply the same two updates in the same order, the order of blobs within entries within batches: a key sent with its bytes is inserted, or moved to the most recent end if present, and then the least recently used keys are evicted until the total is within the budget; a key sent alone is moved to the most recent end. A tensor larger than the budget is sent with its bytes and not inserted. Because the mirror is exact, a key sent alone is always present on the executor, and no reply is needed to decide what to send.

The executor applies a batch's cache updates before it executes the batch's entries, so an entry skipped after a failure still updates the table. An operator reads a cached upload through `torch.frombuffer` over the table's bytes, which operators on the upload path only read. `Client.set_upload_cache_bytes(n)` changes the budget on both ends, evicting at once; `0` turns the cache off. The client counts uploads sent as digests and the bytes they saved in `Stats.cache_hits` and `Stats.cache_saved_bytes`.

### Transport <!-- id: forwarding-transport -->

> The client and the worker talk through a `Transport` with three methods, so the stream underneath can be replaced without touching either.

```python
class Transport(Protocol):
    def send(self, head: bytes, buffers: Sequence[memoryview]) -> None: ...
    def recv(self) -> tuple[bytes, list[bytearray]]: ...
    def close(self) -> None: ...
```

`head` is a pickled message whose tensors are replaced by buffer indices. `buffers` are written in order without being joined to the head.

Both implementations put the frames of [Frames](#frames) on the wire: a message is a head frame, `REQUEST` from client to executor and `REPLY` back, whose payload is the buffer count, the buffer lengths and `head`, followed by the buffers as `DATA` frames written from the caller's memory and read into preallocated buffers. Device messages use stream 2, which no call uses because calls take odd stream ids.

`ChannelTransport` implements it on a session's persistent channel, beside the calls. The channel's reader hands every stream 2 reply to the transport, and the call worker's frame reader hands every stream 2 request to the executor thread. A thread waiting for a device reply polls the channel's read descriptor without blocking for up to 2 ms before it blocks in a read, because a dispatching thread that sleeps through the round trip resumes on a core that has left its fast state, which measured 1.1 ms of extra CPU per step on lab_docker with a read every step. `StreamTransport` implements it over a readable and a writable file descriptor, for an executor started by `connect`.

### Failure semantics <!-- id: forwarding-failure -->

> An operator that raises on the runtime is reported at the next synchronization, with its overload name and the runtime's traceback, and the session stays usable.

The worker records the first failure and skips the operators after it until a synchronization asks. The reply carries the failure, the client raises `RemoteError` whose message names the operator and whose `remote_traceback` is the runtime's, and the worker clears the failure. An operator that reads a handle whose producer failed or was skipped raises at the following synchronization, naming the handle. Tensors whose operators succeeded keep their values.

A lost worker process or link raises `RuntimeLost`, and the session is discarded.

An executor that ends because of an exception sends one last message, a failure naming the exception, before it stops, so the client stops waiting at once instead of waiting for a reply that cannot come. This holds at startup and in the middle of a session, on the call worker's channel and as a process of its own. The client discards the executor and raises:

- `ConfigError` when the executor could not start because a module is missing from the runtime's environment, such as `torch`. The message names the exception, for example `ModuleNotFoundError: No module named 'torch'`, and for `torch` says to add it to the project's dependencies. It is not retried, because a fresh runtime builds the same environment from the same lock.
- `RuntimeLost`, carrying the executor's exception and traceback, for any other exception.

### Version guards <!-- id: forwarding-versions -->

> PyTorch 2.1 or newer is required locally and on the runtime.

`_make_wrapper_subclass`, `TorchFunctionMode` and `torch.utils._pytree` are each present in 2.1. An older PyTorch raises `UnsupportedMode` naming the version found and the version needed.

### The driver stand-in is removed <!-- id: letify-core -->

> `host="local"` does not load letify-core. Standing in for the CUDA driver was replaced by operator forwarding, and the driver stand-in was removed from the tree.

Measured on 2026-09-14 against a Tesla P100 server with torch 2.5.1 cu121: libcudart 12.1 resolves 425 driver symbols by name and the stand-in `libcuda.so.1` exports 20, so CUDA initialization fails with `cudaErrorInsufficientDriver`. The private `cuGetExportTable` blocks adding symbols one by one, and PyTorch kernels arrive through fatbinary registration that `cuModuleLoadData` does not see. Operator forwarding depends on PyTorch's public extension points instead of the driver's private ones.

The crates `letify-wire`, `letify-driver` and `letify-agent` and the module `letify.remoting.probe` are not in the tree. The code is at the git tag `archive/cuda-driver-forwarding`. A stand-in at the CUDA runtime API layer, which libcudart does not need driver symbols for, is proposed in [pull request 74](https://github.com/DarkPyonix/letify/pull/74). `letify-core/` holds the crates `letify` and `letify-link`.

### CUDA runtime API forwarding <!-- id: cuda-runtime-forwarding -->

> `host="local"` serves any framework that reaches the GPU through the CUDA runtime, by standing in for `libcudart` rather than for the driver.

This section is a hypothesis on its own branch and reaches `develop` only if the experiment adopts it. It answers three needs that operator forwarding cannot: a framework other than PyTorch (JAX, TensorFlow), a CUDA extension or Triton kernel compiled in the local process, and a GPU shared at low latency by several processes on one LAN, such as a darkpyonix kernel or Ember.

The stand-in is a `libcudart.so.12` that the local process loads ahead of the real one. It forwards each runtime API call over the framed protocol to an agent on the runtime that calls the real `libcudart`. Kernel images arrive through `__cudaRegisterFatBinary` and `__cudaRegisterFunction`, which a runtime stand-in receives directly, so each fatbinary is sent once and registered on the agent, and a launch names the registered function. This is the step the driver stand-in could not see.

Launches, copies and memsets are queued without waiting, as operator forwarding batches operators, and a synchronizing call (`cudaStreamSynchronize`, `cudaDeviceSynchronize`, a device to host copy, an event query) is the only round trip, so N7 holds here too.

cuBLAS, cuDNN and NCCL reach the driver through the private `cuGetExportTable` and do not go through `libcudart` for their own kernels. They are forwarded as libraries: the stand-in also provides `libcublas`, `libcublasLt` and `libcudnn` whose calls are forwarded whole to the agent's real libraries, with device pointers passed as the agent's addresses. A library that is not forwarded this way is refused when it loads, naming it, rather than failing at its first call.

The experiment decides whether this holds. It is adopted when, on dept_gpu (LAN, below 1 ms round trip): a JAX and a TensorFlow training step run unchanged with `host="local"`; a Triton kernel compiled locally runs on the runtime; and the PyTorch benchmark step is within 1.2x of operator forwarding. It is rejected if cuBLAS or cuDNN forwarding needs symbols that are not exported, or if the step is more than 2x operator forwarding.

The code this starts from is the archived driver stand-in at tag `archive/cuda-driver-forwarding`: `letify-wire` (the protocol), `letify-driver` and `letify-agent`.

## Command line

> Every command prints for a person by default and for a program with `--json`, through one renderer, `letify/render.py`.

### Output conventions

A style is chosen per stream, so standard output and standard error decide separately:

| Setting | Rule |
|---|---|
| Colour | Only when the stream is a terminal and `NO_COLOR` is unset or empty |
| Characters | Block characters and symbols when the stream encoding is UTF-8, ASCII otherwise |
| Width | `shutil.get_terminal_size`, 80 columns when it cannot be read |

| Mark | UTF-8 | ASCII | Colour | Means |
|---|---|---|---|---|
| success | `✓` | `+` | green | The command did what was asked |
| failure | `✗` | `x` | red | It did not, and the line says why |
| warning | `!` | `!` | yellow | It ran, with something to notice |

A heading, an alias at the top of a block and a table's column names are bold. Secondary text, such as a note, a path hint or a reset date, is dim. A table left-aligns each column to its longest cell with two spaces between columns and names its columns in capitals.

A `LetifyError` that reaches the command line prints `✗ <message>` on standard error and exits with 1. An argument error is argparse's own and exits with 2.

`--json` prints the records with no styling on `providers`, `devices`, `status`, `usage`, `utilization` and `efficiency`.

Connection decision lines stay on standard error as `letify: <message>`, with the content set by Transport. When standard error is a terminal with colour, the `letify:` prefix is dim and nothing else changes.

### Commands

| Command | Prints |
|---|---|
| `providers` | A table `ALIAS  KIND  PERSISTENCE`. A provider that cannot be built has `✗ unavailable: <reason>` in place of kind and persistence. `--json` is a list of `{alias, kind, persistence}` or `{alias, unavailable}` |
| `devices` | A table `PROVIDER  ACCELERATORS`, the accelerators joined by `, `. `--json` is the mapping from alias to accelerator names |
| `status` | The header `<name>  <live> live, <busy> busy`, one block per live runtime, then a table `PROVIDER  ACCELERATOR  RESERVED  INDICES` with reserved as `<reserved>/<count>`. With no runtime the blocks are replaced by `no live session in this process`. `--json` is `Launcher.status()` |
| `usage`, `utilization` | As Remaining usage and GPU utilization describe |
| `efficiency` | `<p>% of a direct run`. `--json` is `{"efficiency": <fraction>}` |
| `check` | `✓ <alias> answers`, then the machine's output indented by 2 spaces |
| `login` | `✓ <alias> declared in <home>`, or `! <alias> was already declared in <home>, so nothing was asked for`, then `✓ <alias> referenced in <project>, which is safe to commit` |
| `logout` | `✓ <alias> removed from <home>`, then the note about the project reference, dim |
| `stubs` | `✓ <path written>` |
| `setup <tool>` | `✓ <tool> <version> at <path>`, or with `--where` the `cache`, `link`, `PATH` and `uses` lines, as Installing external tools describes |

A runtime block in `status` is:

```
run-1  lab.P100  busy
  cards 0, 1  host remote  link forward-ssh, 42.0 ms
  up 1 h 2 min  idle 3 min
  about 2.07 compute units so far at 2.00 compute units/hour
  [████████████████████░░░░░░░░░░░░░░░░░░░░] 50% used
  50.00 compute units left of 100.00
```

The header ends `busy` while a call runs and `idle` otherwise. `cards` is left out where the provider assigns the device, `link` where there is none, and the round trip where it was not measured. The cost line needs a usage record with a rate, and is uptime times the rate, so it is an estimate and says `about`. The gauge and amount lines are the usage block's own lines for that record.

### Installing external tools <!-- id: confirmed-tool-install -->

> letify installs a missing `eci` only when `letify setup eci` or `letify login elice` asks, and says so on standard error. It is fetched from Elice's GitHub release, verified against pinned SHA-256 digests, cached per version under `~/.letify/tools` and linked into the project's virtual environment. The binary is not part of letify or covered by its license, and letify never writes to a shared `PATH` directory.

| Tool | Pinned version | Release | Assets |
|---|---|---|---|
| `eci` | `letify.install.ECI_VERSION` | `https://github.com/elice-dev/eci-cli/releases/download/<version>/` | `eci-darwin-arm64-<version>.tar.gz`, `eci-linux-x86_64-<version>.tar.gz`, `eci-windows-x86_64-<version>.zip` |

**Lookup.** When letify needs a tool it takes the first of:

1. The project environment: `<venv>/bin/<tool>`, or `<venv>\Scripts\<tool>.exe` on Windows. The environment is `sys.prefix` when letify runs inside a virtual environment, and otherwise `.venv` in the working directory when it holds `pyvenv.cfg`. A link letify made for another version is skipped here and replaced in step 2.
2. The cache for the pinned version, `~/.letify/tools/<tool>/<version>/<tool>` (`.exe` on Windows). A hit is linked into the project environment as below.
3. `PATH`. A user's own install is used as it is and never replaced.
4. The confirmed install.

An account's `eci_binary`, when set, skips the lookup and is run as written.

**A download that cannot reach its host fails fast and says which host.** The connection is made first with a 10 second timeout of its own, before the request, so a host a network blocks fails in seconds rather than after the 60 second read timeout, and twice that when a release redirects to a second host. The error names the host and the port it could not reach, says the download was refused rather than that the tool is broken, and points at the account's `eci_binary` for a machine that has to fetch the archive another way. A network that blocks `release-assets.githubusercontent.com` while `github.com` itself answers is what this is for, and it was measured on one.

letify does not reach for another host of its own accord. The host a release redirects to is an implementation detail of the service, not an interface, so a hard coded alternative would fail everyone the day it changes rather than only the blocked network. A blocked network configures the way in once.

**Installing on need.** `eci` is never installed without being asked: `letify login elice` asks first, as [Elice machines](#elice-machines) describes, and otherwise only `letify setup eci` installs it. Two lines go to standard error, as connection decision lines do:

- before the download, `letify: installing <tool> <version> from <asset URL> into <version directory>`
- after it, `letify: <tool> <version> verified sha256 <digest>, linked at <path>`, where the path is the project link, or the cache path when nothing is linked

**Download progress.** The asset download reports progress on standard error, because a release archive can take minutes over a slow link. The download reads 64 KiB at a time. On a terminal one line is redrawn in place with a carriage return, at most every 0.1 s and once at the end: `letify: downloading <tool> <version> [<gauge>] <percent>% <done>/<total> MiB <rate> MiB/s`, where the gauge is the command line gauge 20 cells wide. When the server sends no `Content-Length` the gauge and percent are left out and the line shows `<done> MiB <rate> MiB/s`. The finished line ends with a newline. When standard error is not a terminal, nothing is redrawn: one line without a gauge is written at 25, 50, 75 and 100 percent, or a single line at the end when the size is unknown, so a log file gets at most four lines. `checksums.txt` is small and shows no progress.

A missing `eci` that is not installed fails with the install instructions followed by `Install it with: letify setup eci`.

**Installing.**

1. The asset for this operating system and architecture and the release's `checksums.txt` are downloaded with `urllib`. A platform with no asset fails with the releases page.
2. The asset's SHA-256 must equal the digest pinned in `letify.install` for that asset, and the line naming the asset in `checksums.txt` must carry the same digest. A mismatch fails naming both digests and writes nothing.
3. The archive is read member by member. A member whose path is absolute or contains `..`, or that is a device, a hard link, or a symbolic link pointing outside the archive, refuses the whole archive. For `eci` the whole bundle is kept with its top directory stripped, because the `eci` binary loads the libraries next to it.
4. Extraction goes to a temporary directory next to the version directory, which is renamed onto `~/.letify/tools/<tool>/<version>/` after the binary is found in it. The binary is mode 0555 and every other file loses its write bits.

Elice's `install.sh` is not run, because it writes to `/usr/local` or `~/.local`, may call `sudo`, and appends to the user's shell profile. letify downloads the asset that script downloads and checks it against the same `checksums.txt`.

**Linking.** With a project environment, the cached tool is linked to `<venv>/bin/<tool>` and recorded in the marker file `<venv>/bin/.letify-<tool>`, which holds the version.

- `eci` is a launcher that runs the cached binary with the same arguments: a `#!/bin/sh` script with `exec`, or a `.cmd` file on Windows, because a hard link separated from the bundle cannot find its libraries.
- An existing link whose marker names another version is replaced.
- A file at that path that has no marker and is not the same file as the cache is not letify's. It is left untouched, `! <path> exists and was not created by letify; using <cache path>` is printed, and the cache path is used.

With no project environment nothing is linked and the cache path is used.

**`letify setup eci`** runs the lookup, installs into the cache when nothing is found, links into the project environment, prints the two `letify:` lines when it installed, and prints `✓ <tool> <version> at <path>`. `--where` installs nothing and prints four aligned lines: `cache` with the cache path and `present` or `missing`, `link` with the link path and `letify <version>`, `not letify's`, `missing` or `no project environment`, `PATH` with the path found or `none`, and `uses` with the path the lookup chose or `nothing`.

### Machine-readable output <!-- id: machine-readable-output -->

> `letify usage --json`, `letify utilization --json` and `letify status --json` print JSON whose field names and types are a contract: a field may be added, but none is renamed, removed or retyped.

Each command prints one JSON document on standard output and exits 0. An error that stops the command prints a message on standard error and exits non zero, with nothing on standard output. The formatting of the human output does not change the JSON.

`letify usage --json` prints a list with one object per declared alias, in configuration order. A usage object carries every field of the `Usage` record under "Remaining usage", all keys always present:

| Key | Type |
|---|---|
| `alias`, `kind`, `unit`, `source` | string |
| `remaining`, `limit`, `used`, `rate_per_hour` | number or null |
| `resets_at`, `as_of` | number of Unix seconds, or null |
| `unmetered` | boolean |
| `note` | string or null |
| `resources` | list of `{"name", "unit"}` strings with `remaining`, `used`, `limit` and `resets_at` as number or null, empty when the account has no further allowance |

An alias whose provider cannot be built prints `{"alias": <string>, "unavailable": <string>}` instead.

`letify utilization --json` prints a list of rows as "GPU utilization" describes: one per `machine` provider and one per `session` instance with an accelerator. A row has `alias`, `kind` and `scope` (string), `accelerator` (string, or null on a `machine` row), `devices` (list) and `reason` (string or null, why `devices` is empty). A device object has `index` (integer), `name` (string), `utilization_percent`, `memory_used_gb`, `memory_total_gb`, `memory_percent`, `temperature_c`, `power_w` (number or null each), `holder` (one of `letify`, `others`, `mine`, `free`, `unknown`, or null on a `session` row), `users` (list of strings, the owners when `holder` is `others`) and `reserved` (boolean). An alias whose provider cannot be built prints `{"alias": <string>, "unavailable": <string>}`.

`letify status --json` prints the `Launcher.status()` object described under "Status reporting": `name` (string), `live` and `busy` (integer), `devices` (object keyed by alias, then by accelerator, each `{"count": integer, "reserved": integer, "indices": [integer]}`), `runtimes` (list of `{"name", "provider", "accelerator", "placement"}` strings, `devices` list, `busy` and `persistent_channel` booleans, `idle_seconds` number), `declared` and `config_sources` (lists of strings). `letify status` without the flag prints the same document.

### Editor extension <!-- id: editor-extension -->

> `letify-ext/` is a VS Code extension that shows the remaining quota and GPU load in the status bar, read only through the JSON above.

The extension is published under the `darkpyonix` publisher, which is the account that owns the repository, so its Marketplace identity is `darkpyonix.letify-status`. The `publisher` field of `letify-ext/package.json` has to match the account a release is pushed from, or `vsce` refuses the upload.

The extension runs `uv run letify <command> --json` in the first workspace folder. The command is the setting `letify.command`. It reads usage every `letify.usageIntervalSeconds`, 60 by default, and utilization and status every `letify.utilizationIntervalSeconds`, 10 by default while its view is visible and at the usage interval otherwise. It makes no network call of its own and writes no credential anywhere.

The quota status bar item shows the account with the lowest remaining share, `remaining / limit`, as `<alias> <percent>% left`, with `(<time to reset>)` when `resets_at` is known. An account with no limit is ranked after every account with one. The item turns to the warning color when the share left is below `letify.warningPercent`, 20 by default, and to the error color below `letify.errorPercent`, 5 by default. The GPU item shows `GPU <free>/<total> free <mean>%` when any device reports a `holder`, where a device is free when its `holder` is `free`. When no device reports one it shows `GPU <busy>/<total> busy <mean>%`, where a device is busy at `letify.busyPercent`, 10 by default, or above. The mean is over devices that report utilization.

Hovering either item shows its cards. Clicking one opens the letify view with the tabs Quota, GPU and Runtimes. A quota card shows a gauge of the share used, the reset time, the share of the period elapsed where the period length is known (7 days for `GPU hours`, the calendar month for `USD`), the projection `used / elapsed share` capped at 999 percent, and the hourly rate. Each record in `resources` adds a row under them: its `name`, the amount left of its limit, a gauge of the share used when the limit is known, and its reset time. A GPU card shows, per device, utilization and memory gauges, temperature, power and the holder label:

| `holder` | Label |
|---|---|
| `letify` | `letify reserved` |
| `others` | `other users: <users>` |
| `mine` | `yours` |
| `free` | `free` |
| `unknown` | `unknown` |
| null | `letify reserved` when `status` lists the index as reserved, nothing otherwise | Daily history is the mean GPU utilization and the quota spent per UTC day, kept by the extension in its own storage for 30 days from its own samples.

## Packaging

> One install, `uv add letify`, with no extras. It installs cloudpickle and blake3 and nothing else.

letify is a dependency inside a research repository, so it adds as little as possible to that repository's environment.

Provider tools run out of process and never in the user's `.venv`. Colab runs through `uv tool run --from google-colab-cli colab`. Modal's client runs in the Modal adapter, in a uv environment started with `uv run --no-project --with "modal>=1.0,<2"`, and its sign in runs through `uv tool run --from modal modal`. Elice uses the standard library HTTP client. The `gcs` blob store uses a standard library client too.

uv must be installed. letify finds it from the `UV` environment variable, then from `PATH`. If neither has it, letify raises an error that says uv is required.

The Python code is pure and links no Python extension. The `letify-link` binary of letify-core is built in CI and placed in `letify/remoting/lib/`, so each release has one wheel per desktop platform, tagged `py3-none-<platform>`:

| Platform | Wheel platform tag |
|---|---|
| Linux x86_64 | `manylinux_2_28_x86_64` |
| Linux aarch64 | `manylinux_2_28_aarch64` |
| Windows x86_64 | `win_amd64` |
| Windows arm64 | `win_arm64` |
| macOS arm64 | `macosx_11_0_arm64` |
| macOS x86_64 | `macosx_10_12_x86_64` |

Linux wheels are built inside the `manylinux_2_28` containers, so the binaries need glibc 2.28 or newer. That covers RHEL 8, Debian 10 and Ubuntu 18.10 onward. The sdist carries no binaries, and an install from it has no `letify-link`, so every letify-link path is skipped, as the sidecar's Absence item says.

### Versioning and releases <!-- id: versioning -->

> One version for everything, read from `pyproject.toml`, and a release is the push of the tag `v<version>`.

`[project].version` in `pyproject.toml` is the source of truth. These carry the same value:

| File | Field |
|---|---|
| `letify/__init__.py` | `__version__` |
| `letify-core/Cargo.toml` | `[workspace.package].version`, and the `letify` and `letify-link` entries in `Cargo.lock` |
| `letify-core/letify/Cargo.toml` | the pin `version = "=<version>"` of the dependency `letify-link` |
| `letify-ext/package.json` | `version`, and `version` and `packages[""].version` in `package-lock.json`, when `letify-ext/` exists |
| Git tag | `v<version>` |

`python scripts/version.py set <version>` writes all of them and `python scripts/version.py check [--tag v<version>]` exits 1 naming each file that disagrees. The `ci` workflow runs the check on every push and pull request, and the `publish` workflow runs it with the pushed tag before building anything.

Pushing a tag `v*` runs `.github/workflows/publish.yml`. It builds the sdist, the six platform wheels above and, when `letify-ext/` exists, the extension's `letify-ext-<version>.vsix` after its unit tests pass. It then creates the GitHub Release for the tag with every one of those files attached, and uploads the sdist and wheels to PyPI. The extension is not published to the VS Code Marketplace.

The same tag also runs `.github/workflows/publish-crates.yml`, which publishes two crates to crates.io at the same version: `letify-link` first, then `letify`. `letify-link` is the connection library of [letify-link](#letify-link), published as it is with its binary `letify-link`. `letify` is the Rust face of the project: a library crate in `letify-core/letify` that depends on `letify-link` and re-exports it whole as `letify::link` (`pub use letify_link as link`), so the whole public API of letify-link is reachable under `letify::link` and nothing is renamed or filtered. The Cargo feature `relay` of `letify` enables `letify-link/relay`. `letify` also keeps the constant `VERSION`. `letify` depends on `letify-link` with `version = "=<version>"` and a `path`, so a published `letify` always builds against the `letify-link` of its own release, and `scripts/version.py` keeps that pin equal to the version. A crate that is not meant for use outside letify sets `publish = false`.

The workflow checks before it uploads anything: the tag agrees with every version file, the tagged commit is on `develop`, the workspace builds and its tests pass, and `scripts/publish-crates.sh --dry-run` packages and builds both crates. The script lists the crates whose version is not yet on crates.io, in the order `letify-link`, `letify`, and runs one `cargo publish --locked` over that list, which uploads a dependency before its dependent and waits for the index. A plain `cargo publish -p letify --dry-run` would fail while the new `letify-link` is not on crates.io, so the dry run names both crates. A crate whose version is already on crates.io is left out, so the rerun of a tag whose `letify` upload failed skips `letify-link` and publishes `letify`, and a rerun of a finished release publishes nothing. The upload comes last, because crates.io never replaces a version: a published number can be yanked but is taken forever. It runs in the GitHub environment `crates-io` with the repository secret `CARGO_REGISTRY_TOKEN`, a crates.io API token scoped to publishing `letify` and the `letify-*` crates. A tag pushed before that secret exists fails at the upload and publishes nothing.

The workflow `.github/workflows/letify-link.yml` checks letify-link on every push and pull request that touches `letify-core/`. It is not a release gate: `publish.yml` and `publish-crates.yml` do not read it and keep their own checks. Its job `test` formats, lints, builds and tests the crate with the Cargo feature `relay` on Ubuntu, macOS and Windows, with `fail-fast` off so one platform's failure does not hide another's. Two further jobs run `cargo check --lib --target` for `aarch64-apple-ios` (on macOS, where Xcode supplies the C compiler that ring's build script needs) and for `aarch64-linux-android` (on Ubuntu, with the C compiler of the runner's NDK). Each mobile target is its own job, so a missing mobile tool fails that job alone.

A `letify-*` crate name is reserved before its first release by pushing the tag `reserve/<crate>`, which runs `.github/workflows/reserve-crates.yml` and publishes version 0.0.0 of that name with no code and a README naming the letify release that ships it. A name crates.io already has is skipped, and a name not of the form `letify-<word>` is refused. The real crate then publishes at letify's version like every other, so 0.0.0 stays below every real release. `letify-link` was reserved this way and now publishes at letify's version.

## Known gaps

> Implemented and unimplemented, stated plainly so nobody builds on a promise.

- **PyTorch forwarding still pays one round trip per value read.** On dept_gpu the benchmark step takes a median 1.31 ms under `host="local"` against 1.72 ms directly when the loss is read once per 50 steps, and 4.94 ms against 1.78 ms when it is read every step. The measurement is in [NETWORK.md](NETWORK.md#pytorch-forwarding-on-dept_gpu).
- **PyTorch forwarding covers one device per session and no CUDA streams, events, graphs or generator state.** Custom CUDA extensions and Triton kernels compiled in this process cannot run, because nothing here compiles for the runtime's GPU. `torch.compile` is untested.
- **`Modal` and `Elice` are not exercised against the live services.** Their code follows each service's published interface, but neither has been run end to end. The `eci` commands and flags come from Elice's CLI documentation. The JSON field names letify reads from `eci` (`devices`, `cpu_vcore`, `pricing_type`, `price_per_hour`, `status`, the public IP, `resource_quota`) come from the models in Elice's Terraform provider, elice-dev/terraform-provider-eci, and are not checked against `eci` output. The field names above and the `ubuntu` login user were checked against `eci` 0.2.1 output on a live organization on 2026-09-15.
- **`eci compute vm launch` takes the machine password as an argument.** It is visible to other local users that can list processes while the launch runs. letify generates a password per account and never prints it. The Modal adapter's calls were checked against the signatures of Modal 1.5.5, and `letify login modal` has not been run against Modal's sign in.
- **The connection pipeline is not exercised against live networks.** `Rendezvous`, `Strategy`, `Link`, `Probe`, `Pipeline`, `LinkCache` and the remote agent are implemented and tested over loopback sockets and faked commands. Installing and starting `sshd` on a Colab VM over `colab exec` is not yet checked against a live runtime.
- **letify runs no command on an Elice machine through `eci`.** Elice's remote half runs over forward SSH to the machine's public IP, and the punch strategies need that SSH to succeed first.
- **Orphan reconciliation is not implemented.** A session whose controlling machine was killed outright is released by the lease on the providers where the process is the cost. Where the platform bills for the machine and takes no deadline, nothing ends it: an Elice machine bills compute until it is stopped. The intended answer is that the next letify process asks the provider what is running under this project's name and ends what nothing is watching, with a command to do it on demand. Neither exists yet.
- **Persistence detection is not implemented.** Deciding a machine's disk policy by writing a marker file and looking for it in a later runtime is a decision recorded here, not yet code.
