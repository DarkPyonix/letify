//! The relay role (Cargo feature `relay`): a node that forwards the bytes of two authenticated
//! nodes to each other, and the dialer that reaches a peer through one. It owns the relay
//! handshake policy, the pairing of two requests, the splice and its limits. It does not own
//! the end-to-end session, which runs over the spliced connection as an ordinary subflow, and
//! it never reads what the clients write after pairing.
//!
//! Wire format after the Noise IK handshake of `handshake.rs`, with the relay as responder:
//!
//! - Request, client to relay: a 2 byte big endian length and the Noise transport ciphertext
//!   (nonce 0) of the wanted peer's node id (32 bytes) and the pairing token (16 bytes).
//! - Reply, relay to client: a 2 byte length and the ciphertext (nonce 0 of the other
//!   direction) of a status byte, 0 paired or 1 refused, then a short English reason.
//! - After status 0 both connections carry the session bytes verbatim.

use std::collections::{HashMap, HashSet};
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use snow::StatelessTransportState;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, Semaphore};
use tokio::time::Instant;

use crate::acceptor::{Accepted, Acceptor};
use crate::config::Config;
use crate::handshake;
use crate::identity::{Identity, NodeId, PeerPolicy};
use crate::paths::Candidate;
use crate::rendezvous::{Message, Rendezvous, recv_message, send_message};

/// Length of the pairing token.
pub const TOKEN_LEN: usize = 16;

/// A fresh random pairing token. Both peers of a relayed path must use the same one.
pub fn new_token() -> [u8; TOKEN_LEN] {
    let mut t = [0u8; TOKEN_LEN];
    getrandom::getrandom(&mut t).expect("the operating system supplies random bytes");
    t
}

/// Settings of a relay, chosen by its operator.
#[derive(Clone, Debug)]
pub struct RelayConfig {
    /// Time a client has to finish the handshake and send its request, together. Default 4 s.
    pub handshake_timeout: Duration,
    /// Unauthenticated connections held at once, whoever they come from. Default 64.
    pub max_preauth: usize,
    /// Unauthenticated connections held at once from one source address. Default 4.
    pub max_preauth_per_ip: usize,
    /// Waiting requests held at once, all clients together. Default 4096.
    pub max_waiting: usize,
    /// Time a request waits for its counterpart. Default 30 s.
    pub pair_timeout: Duration,
    /// Waiting requests one client may hold. Default 64, sized for a hub that serves many
    /// devices; an operator of a small relay lowers it.
    pub max_pending: usize,
    /// Size of the buffer of one direction of a pair. Default 16 KiB.
    pub buffer_bytes: usize,
    /// Bytes per second the relay forwards from one client. The budget is shared per pair: each
    /// live pair of the client gets `rate_limit / n` in the direction the client writes, where
    /// `n` is the number of live pairs of that client. Default none.
    pub rate_limit: Option<u64>,
    /// Bytes per second one pair may carry in the direction one client writes, whatever the
    /// client budget. A pair is held to the smaller of this and its share. Default none.
    pub pair_rate_limit: Option<u64>,
    /// Connections the relay serves at once. Default 1024.
    pub max_connections: usize,
}

impl Default for RelayConfig {
    fn default() -> Self {
        RelayConfig {
            handshake_timeout: Duration::from_secs(4),
            max_preauth: 64,
            max_preauth_per_ip: 4,
            max_waiting: 4096,
            pair_timeout: Duration::from_secs(30),
            max_pending: 64,
            buffer_bytes: 16 << 10,
            rate_limit: None,
            pair_rate_limit: None,
            max_connections: 1024,
        }
    }
}

/// The live pairs of one client, which divide the client's rate budget between them.
#[derive(Default)]
struct ClientShare {
    live: AtomicUsize,
}

/// Spreads the bytes one client writes into one pair over time: a caller waits until its bytes
/// fit under the pair's current rate. The rate is read at each call, so it follows the number
/// of live pairs of the client. Dropping the limiter releases the pair's share.
struct Limiter {
    client: Arc<ClientShare>,
    budget: Option<u64>,
    cap: Option<u64>,
    next: tokio::sync::Mutex<Instant>,
}

impl Limiter {
    fn new(client: Arc<ClientShare>, budget: Option<u64>, cap: Option<u64>) -> Limiter {
        client.live.fetch_add(1, Ordering::SeqCst);
        Limiter {
            client,
            budget,
            cap,
            next: tokio::sync::Mutex::new(Instant::now()),
        }
    }

    fn rate(&self) -> f64 {
        let live = self.client.live.load(Ordering::SeqCst).max(1) as f64;
        let share = self.budget.map(|b| b as f64 / live);
        let cap = self.cap.map(|c| c as f64);
        let rate = match (share, cap) {
            (Some(s), Some(c)) => s.min(c),
            (Some(r), None) | (None, Some(r)) => r,
            (None, None) => f64::INFINITY,
        };
        rate.max(1.0)
    }

    async fn acquire(&self, n: usize) {
        let rate = self.rate();
        if !rate.is_finite() {
            return;
        }
        let wake = {
            let mut next = self.next.lock().await;
            let now = Instant::now();
            let start = (*next).max(now);
            *next = start + Duration::from_secs_f64(n as f64 / rate);
            start
        };
        tokio::time::sleep_until(wake).await;
    }
}

impl Drop for Limiter {
    fn drop(&mut self) {
        self.client.live.fetch_sub(1, Ordering::SeqCst);
    }
}

struct Conn {
    tcp: TcpStream,
    crypto: Arc<StatelessTransportState>,
    node: NodeId,
}

struct Waiting {
    serial: u64,
    conn: Conn,
}

type PairKey = (NodeId, NodeId, [u8; TOKEN_LEN]);

/// A running splice, kept so that a revoke can close it.
struct Live {
    ends: [NodeId; 2],
    close: Arc<Notify>,
}

/// The allow list edits made while the relay runs, on top of the policy it started with.
#[derive(Default)]
struct Edits {
    allowed: HashSet<NodeId>,
    revoked: HashSet<NodeId>,
}

struct Inner {
    identity: Identity,
    /// The startup policy combined with the edits.
    policy: PeerPolicy,
    edits: Arc<Mutex<Edits>>,
    live: Mutex<HashMap<u64, Live>>,
    cfg: RelayConfig,
    link: Config,
    waiting: Mutex<HashMap<PairKey, Waiting>>,
    shares: Mutex<HashMap<NodeId, Arc<ClientShare>>>,
    serial: AtomicU64,
    preauth: Preauth,
    /// The instance id this relay names itself by in a version 2 handshake (SPEC Session 4),
    /// one per relay process like an acceptor's.
    instance: handshake::Instance,
}

/// The budget of connections that have not yet sent a request.
struct Preauth {
    slots: Arc<Semaphore>,
    per_ip: Mutex<HashMap<IpAddr, usize>>,
}

/// A held unauthenticated slot, released on drop (or when the request has been read).
struct PreauthGuard {
    inner: Arc<Inner>,
    ip: IpAddr,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl Drop for PreauthGuard {
    fn drop(&mut self) {
        let mut map = self.inner.preauth.per_ip.lock().unwrap();
        if let Some(n) = map.get_mut(&self.ip) {
            *n -= 1;
            if *n == 0 {
                map.remove(&self.ip);
            }
        }
    }
}

impl Inner {
    /// Take an unauthenticated slot for a connection from `ip`, or none when either the global
    /// or the per-address budget is spent.
    fn preauth_slot(self: &Arc<Self>, ip: IpAddr) -> Option<PreauthGuard> {
        let permit = self.preauth.slots.clone().try_acquire_owned().ok()?;
        let mut map = self.preauth.per_ip.lock().unwrap();
        let n = map.entry(ip).or_insert(0);
        if *n >= self.cfg.max_preauth_per_ip {
            return None;
        }
        *n += 1;
        Some(PreauthGuard {
            inner: self.clone(),
            ip,
            _permit: permit,
        })
    }
}

/// A relay bound to a TCP address.
pub struct Relay {
    listener: TcpListener,
    inner: Arc<Inner>,
}

impl Relay {
    /// Bind `addr`. `policy` decides which nodes may use the relay: `PeerPolicy::allow` for an
    /// allow list, `PeerPolicy::from_fn(|_| true)` for an open relay.
    pub async fn bind(
        addr: &str,
        identity: Identity,
        policy: PeerPolicy,
        cfg: RelayConfig,
    ) -> io::Result<Relay> {
        let listener = TcpListener::bind(addr).await?;
        let edits = Arc::new(Mutex::new(Edits::default()));
        let gate = {
            let edits = edits.clone();
            PeerPolicy::from_fn(move |id| {
                let e = edits.lock().unwrap();
                let id = id.canonical();
                !e.revoked.contains(&id) && (e.allowed.contains(&id) || policy.accepts(&id))
            })
        };
        let cfg_preauth = cfg.max_preauth;
        let link = Config {
            handshake_timeout: cfg.handshake_timeout,
            ..Config::default()
        };
        Ok(Relay {
            listener,
            inner: Arc::new(Inner {
                identity,
                policy: gate,
                edits,
                live: Mutex::new(HashMap::new()),
                cfg,
                link,
                waiting: Mutex::new(HashMap::new()),
                shares: Mutex::new(HashMap::new()),
                serial: AtomicU64::new(0),
                preauth: Preauth {
                    slots: Arc::new(Semaphore::new(cfg_preauth)),
                    per_ip: Mutex::new(HashMap::new()),
                },
                instance: handshake::new_instance(),
            }),
        })
    }

    /// The address the relay listens on.
    pub fn local_addr(&self) -> SocketAddr {
        self.listener
            .local_addr()
            .expect("a bound listener has an address")
    }

    /// The node id clients must register for this relay.
    pub fn node_id(&self) -> NodeId {
        self.inner.identity.node_id()
    }

    /// Admit `node` from now on, whatever the startup policy says. See [`RelayHandle::allow`].
    pub fn allow(&self, node: NodeId) {
        self.inner.allow(node);
    }

    /// Refuse `node` and close its live splices at once. See [`RelayHandle::revoke`].
    pub fn revoke(&self, node: NodeId) {
        self.inner.revoke(node);
    }

    /// A cloneable handle for `allow` and `revoke` that outlives [`Relay::run`], which consumes
    /// the relay.
    pub fn handle(&self) -> RelayHandle {
        RelayHandle {
            inner: self.inner.clone(),
        }
    }

    /// Serve until the task is dropped.
    pub async fn run(self) {
        let slots = Arc::new(Semaphore::new(self.inner.cfg.max_connections));
        loop {
            let Ok((tcp, peer_addr)) = self.listener.accept().await else {
                // Accept errors such as too many open files are transient.
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            };
            let Ok(permit) = slots.clone().try_acquire_owned() else {
                continue;
            };
            // A connection over the unauthenticated budget is closed with no reply.
            let Some(guard) = self.inner.preauth_slot(peer_addr.ip()) else {
                continue;
            };
            let inner = self.inner.clone();
            tokio::spawn(async move {
                let _ = serve(inner, tcp, guard).await;
                drop(permit);
            });
        }
    }
}

/// Changes the allow list of a running relay.
#[derive(Clone)]
pub struct RelayHandle {
    inner: Arc<Inner>,
}

impl RelayHandle {
    /// Admit `node` from now on, whatever the startup policy says, and undo an earlier revoke.
    pub fn allow(&self, node: NodeId) {
        self.inner.allow(node);
    }

    /// Refuse the new handshakes of `node`, drop its waiting requests and close every live
    /// splice that has it on either end, at once. It overrides the startup policy until
    /// [`RelayHandle::allow`] is called for the node.
    pub fn revoke(&self, node: NodeId) {
        self.inner.revoke(node);
    }
}

impl Inner {
    fn allow(&self, node: NodeId) {
        let node = node.canonical();
        let mut e = self.edits.lock().unwrap();
        e.revoked.remove(&node);
        e.allowed.insert(node);
    }

    fn revoke(&self, node: NodeId) {
        let node = node.canonical();
        {
            let mut e = self.edits.lock().unwrap();
            e.allowed.remove(&node);
            e.revoked.insert(node);
        }
        // Dropping a waiting request closes its connection.
        self.waiting.lock().unwrap().retain(|k, _| k.0 != node);
        for live in self.live.lock().unwrap().values() {
            if live.ends.contains(&node) {
                live.close.notify_one();
            }
        }
    }

    fn is_revoked(&self, node: &NodeId) -> bool {
        self.edits
            .lock()
            .unwrap()
            .revoked
            .contains(&node.canonical())
    }
}

fn io_err(why: impl std::fmt::Display) -> io::Error {
    io::Error::other(why.to_string())
}

async fn write_record(
    tcp: &mut TcpStream,
    crypto: &StatelessTransportState,
    plain: &[u8],
) -> io::Result<()> {
    let mut ct = vec![0u8; plain.len() + 16];
    let n = crypto.write_message(0, plain, &mut ct).map_err(io_err)?;
    let mut out = (n as u16).to_be_bytes().to_vec();
    out.extend_from_slice(&ct[..n]);
    tcp.write_all(&out).await?;
    tcp.flush().await
}

async fn read_record(tcp: &mut TcpStream, crypto: &StatelessTransportState) -> io::Result<Vec<u8>> {
    let mut len = [0u8; 2];
    tcp.read_exact(&mut len).await?;
    let mut ct = vec![0u8; u16::from_be_bytes(len) as usize];
    tcp.read_exact(&mut ct).await?;
    let mut plain = vec![0u8; ct.len()];
    let n = crypto.read_message(0, &ct, &mut plain).map_err(io_err)?;
    plain.truncate(n);
    Ok(plain)
}

async fn status(conn: &mut Conn, ok: bool, reason: &str) -> io::Result<()> {
    let mut plain = vec![if ok { 0 } else { 1 }];
    plain.extend_from_slice(reason.as_bytes());
    write_record(&mut conn.tcp, &conn.crypto, &plain).await
}

async fn serve(inner: Arc<Inner>, mut tcp: TcpStream, guard: PreauthGuard) -> io::Result<()> {
    crate::tcp::tune(&tcp)?;
    // The handshake and the request share one deadline. A client the policy refuses, or one
    // that is not speaking the handshake, is just closed.
    let deadline = Instant::now() + inner.cfg.handshake_timeout;
    let est = tokio::time::timeout_at(
        deadline,
        handshake::respond(
            &mut tcp,
            &inner.identity,
            &inner.policy,
            &inner.link,
            inner.instance,
        ),
    )
    .await
    .map_err(|_| io_err("no handshake"))?
    .map_err(io_err)?;
    let crypto = est.crypto;
    let request = tokio::time::timeout_at(deadline, read_record(&mut tcp, &crypto))
        .await
        .map_err(|_| io_err("no request"))??;
    drop(guard);
    if request.len() != 32 + TOKEN_LEN {
        return Err(io_err("malformed request"));
    }
    let want = NodeId::try_from_bytes(request[..32].try_into().unwrap())
        .map_err(io_err)?
        .canonical();
    let token: [u8; TOKEN_LEN] = request[32..].try_into().unwrap();
    let me = est.peer.canonical();
    if inner.is_revoked(&me) {
        return Err(io_err("revoked"));
    }
    let mine = Conn {
        tcp,
        crypto: Arc::new(crypto),
        node: me,
    };

    enum Next {
        Wait(u64),
        Pair(Conn, Conn),
        Refuse(Conn, &'static str),
    }
    let next = {
        let mut waiting = inner.waiting.lock().unwrap();
        if let Some(w) = waiting.remove(&(want, me, token)) {
            Next::Pair(w.conn, mine)
        } else if waiting.contains_key(&(me, want, token)) {
            Next::Refuse(
                mine,
                "a request with this peer and token is already waiting",
            )
        } else if waiting.keys().filter(|k| k.0 == me).count() >= inner.cfg.max_pending {
            Next::Refuse(mine, "too many waiting requests")
        } else if waiting.len() >= inner.cfg.max_waiting {
            Next::Refuse(mine, "the relay has too many waiting requests")
        } else {
            let serial = inner.serial.fetch_add(1, Ordering::Relaxed);
            // The waiting entry owns the connection until the counterpart arrives or it times out.
            waiting.insert((me, want, token), Waiting { serial, conn: mine });
            Next::Wait(serial)
        }
    };
    match next {
        Next::Refuse(mut conn, why) => {
            let _ = status(&mut conn, false, why).await;
        }
        Next::Wait(serial) => {
            tokio::time::sleep(inner.cfg.pair_timeout).await;
            let expired = {
                let mut waiting = inner.waiting.lock().unwrap();
                match waiting.get(&(me, want, token)) {
                    Some(w) if w.serial == serial => waiting.remove(&(me, want, token)),
                    _ => None,
                }
            };
            if let Some(mut w) = expired {
                let _ = status(&mut w.conn, false, "no counterpart arrived in time").await;
            }
        }
        Next::Pair(mut first, mut second) => {
            status(&mut first, true, "").await?;
            status(&mut second, true, "").await?;
            splice(&inner, first, second).await;
        }
    }
    Ok(())
}

fn limiter_for(inner: &Inner, node: NodeId) -> Limiter {
    let share = {
        let mut shares = inner.shares.lock().unwrap();
        // Forget the nodes that have no pair running, so an open relay does not grow without bound.
        shares.retain(|_, s| Arc::strong_count(s) > 1);
        shares.entry(node).or_default().clone()
    };
    Limiter::new(share, inner.cfg.rate_limit, inner.cfg.pair_rate_limit)
}

/// Copy `from` to `to` through one buffer, waiting for the sender's rate limit before each write.
async fn pump(
    mut from: tokio::net::tcp::OwnedReadHalf,
    mut to: tokio::net::tcp::OwnedWriteHalf,
    buffer: usize,
    limiter: Limiter,
) {
    let mut buf = vec![0u8; buffer.max(1)];
    loop {
        let n = match from.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        limiter.acquire(n).await;
        if to.write_all(&buf[..n]).await.is_err() {
            return;
        }
    }
}

/// Copy both directions until either ends or the splice is revoked, then close both connections.
async fn splice(inner: &Inner, a: Conn, b: Conn) {
    let close = Arc::new(Notify::new());
    let id = inner.serial.fetch_add(1, Ordering::Relaxed);
    inner.live.lock().unwrap().insert(
        id,
        Live {
            ends: [a.node, b.node],
            close: close.clone(),
        },
    );
    // A revoke between pairing and registration found no splice to close; it left the mark.
    if inner.is_revoked(&a.node) || inner.is_revoked(&b.node) {
        close.notify_one();
    }
    let (la, lb) = (limiter_for(inner, a.node), limiter_for(inner, b.node));
    let (ar, aw) = a.tcp.into_split();
    let (br, bw) = b.tcp.into_split();
    let buffer = inner.cfg.buffer_bytes;
    tokio::select! {
        _ = pump(ar, bw, buffer, la) => {}
        _ = pump(br, aw, buffer, lb) => {}
        _ = close.notified() => {}
    }
    inner.live.lock().unwrap().remove(&id);
}

/// Reaches a peer through a relay the user registered.
#[derive(Clone)]
pub struct RelayDialer {
    address: String,
    relay: NodeId,
    identity: Identity,
    link: Config,
    pair_wait: Duration,
}

impl RelayDialer {
    /// A dialer for the relay at `address` (`host:port`) whose node id is `relay`.
    pub fn new(address: impl Into<String>, relay: NodeId, identity: Identity) -> Self {
        RelayDialer {
            address: address.into(),
            relay,
            identity,
            link: Config::default(),
            pair_wait: Duration::from_secs(35),
        }
    }

    /// How long to wait for the peer to arrive at the relay. Default 35 s, which is longer than
    /// the relay's default pair timeout, so the relay's refusal is what the caller sees.
    pub fn pair_wait(mut self, wait: Duration) -> Self {
        self.pair_wait = wait;
        self
    }

    /// Connect to the relay, authenticate, ask to be paired with `peer` under `token`, and
    /// return the transport once the peer has asked the same. The peer calls `connect` with this
    /// node's id and the same token.
    pub async fn connect(&self, peer: NodeId, token: [u8; TOKEN_LEN]) -> io::Result<TcpStream> {
        let mut tcp = TcpStream::connect(&self.address).await?;
        crate::tcp::tune(&tcp)?;
        let est = handshake::initiate(&mut tcp, &self.identity, self.relay, &self.link)
            .await
            .map_err(io::Error::from)?;
        let mut request = peer.as_bytes().to_vec();
        request.extend_from_slice(&token);
        write_record(&mut tcp, &est.crypto, &request).await?;
        let reply = tokio::time::timeout(self.pair_wait, read_record(&mut tcp, &est.crypto))
            .await
            .map_err(|_| {
                io::Error::new(io::ErrorKind::TimedOut, "the relay did not pair in time")
            })??;
        match reply.first() {
            Some(0) => Ok(tcp),
            Some(_) => Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "the relay refused: {}",
                    String::from_utf8_lossy(&reply[1..])
                ),
            )),
            None => Err(io_err("empty reply from the relay")),
        }
    }

    /// The dialer as a path manager candidate named `name`, for `peer` and `token`.
    pub fn candidate(
        &self,
        name: impl Into<String>,
        peer: NodeId,
        token: [u8; TOKEN_LEN],
    ) -> Candidate {
        let dialer = self.clone();
        Candidate::new(name, move || {
            let dialer = dialer.clone();
            async move { dialer.connect(peer, token).await }
        })
        .with_kind(crate::PathKind::Relay)
    }
}

/// Decides whether to use the relay that an offer names: the sender, the relay node id and
/// the relay address.
type Trust = Arc<dyn Fn(&NodeId, &NodeId, &str) -> bool + Send + Sync>;

/// The answering side of a [`Message::RelayOffer`](crate::rendezvous::Message::RelayOffer):
/// it dials the relay the offer names, is paired with the sender and hands the transport to an
/// [`Acceptor`]. SPEC.md letify-link, Relay item 15.
pub struct RelayPairing<R> {
    rendezvous: Arc<R>,
    identity: Identity,
    acceptor: Arc<Acceptor>,
    trust: Trust,
    pair_wait: Duration,
}

impl<R> Clone for RelayPairing<R> {
    fn clone(&self) -> Self {
        RelayPairing {
            rendezvous: self.rendezvous.clone(),
            identity: self.identity.clone(),
            acceptor: self.acceptor.clone(),
            trust: self.trust.clone(),
            pair_wait: self.pair_wait,
        }
    }
}

impl<R: Rendezvous + 'static> RelayPairing<R> {
    /// `trust(sender, relay, address)` decides whether to dial that relay for that sender. An
    /// offer names an address, so a `trust` that returns true for everything lets any
    /// rendezvous sender make this node connect to any address.
    pub fn new(
        rendezvous: Arc<R>,
        identity: Identity,
        acceptor: Arc<Acceptor>,
        trust: impl Fn(&NodeId, &NodeId, &str) -> bool + Send + Sync + 'static,
    ) -> Self {
        RelayPairing {
            rendezvous,
            identity,
            acceptor,
            trust: Arc::new(trust),
            pair_wait: Duration::from_secs(35),
        }
    }

    /// How long to wait at the relay for the offerer. Default 35 s, as [`RelayDialer`].
    pub fn pair_wait(mut self, wait: Duration) -> Self {
        self.pair_wait = wait;
        self
    }

    /// Serve one offer. Declines with a `RelayAnswer` and returns `Ok(None)` when `trust`
    /// says no; otherwise answers, pairs at the relay and returns what the acceptor made of
    /// the transport.
    pub async fn handle(
        &self,
        from: NodeId,
        token: [u8; TOKEN_LEN],
        relay: NodeId,
        address: &str,
    ) -> io::Result<Option<Accepted>> {
        let accepted = (self.trust)(&from, &relay, address);
        let answer = Message::RelayAnswer { token, accepted };
        send_message(&*self.rendezvous, from, &answer).await?;
        if !accepted {
            return Ok(None);
        }
        let tcp = RelayDialer::new(address, relay, self.identity.clone())
            .pair_wait(self.pair_wait)
            .connect(from, token)
            .await?;
        let accepted = self.acceptor.accept(tcp).await.map_err(io::Error::from)?;
        Ok(Some(accepted))
    }

    /// Receive from the rendezvous until it fails, serve every `RelayOffer` on its own task
    /// and call `on_accepted(sender, accepted)` for each pairing that yields a transport. Other
    /// messages and undecodable ones are ignored, so use this on a rendezvous that carries
    /// only relay messages, or call [`RelayPairing::handle`] from your own loop.
    pub async fn run(
        &self,
        on_accepted: impl Fn(NodeId, Accepted) + Send + Sync + 'static,
    ) -> io::Result<()> {
        let on_accepted = Arc::new(on_accepted);
        loop {
            let (from, msg) = match recv_message(&*self.rendezvous).await {
                Ok(got) => got,
                Err(e) if e.kind() == io::ErrorKind::InvalidData => continue,
                Err(e) => return Err(e),
            };
            if let Message::RelayOffer {
                token,
                relay,
                address,
            } = msg
            {
                let (this, on_accepted) = (self.clone(), on_accepted.clone());
                tokio::spawn(async move {
                    if let Ok(Some(accepted)) = this.handle(from, token, relay, &address).await {
                        on_accepted(from, accepted);
                    }
                });
            }
        }
    }
}
