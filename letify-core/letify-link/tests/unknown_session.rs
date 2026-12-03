//! Pins SPEC.md letify-link, Session item 1 (protocol versions, responder instance), item 4
//! (joining, waiting for registration) and item 5 (unknown session): a responder that started
//! again refuses a join of a session it never had at once, with a refusal signed by its node
//! key, and the joiner fails that session instead of waiting out the resume window.

mod common;

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use common::*;
use letify_link::{
    Accepted, Acceptor, Candidate, Config, Error, Identity, ManagerConfig, PROTOCOL_VERSION,
    PathManager, PeerPolicy, Session,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream};
use tokio::net::{TcpListener, TcpSocket};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;
use tokio::time::{Instant, timeout};

/// The resume window Ember sets: a session waits an hour for a new path.
fn hour() -> Config {
    Config {
        resume_window: Duration::from_secs(3600),
        ..Config::default()
    }
}

/// A node of the previous release, which speaks version 1 only.
fn version_1(config: Config) -> Config {
    Config {
        versions: 1..=1,
        ..config
    }
}

fn quick() -> ManagerConfig {
    ManagerConfig {
        measure_interval: Duration::from_millis(100),
        redial_initial: Duration::from_millis(20),
        redial_max: Duration::from_millis(200),
        ..ManagerConfig::default()
    }
}

/// A loopback listener on `addr` that may take a port another listener of this process left
/// a moment ago, as a restarted process takes its port again.
fn listen_on(addr: SocketAddr) -> TcpListener {
    let socket = TcpSocket::new_v4().unwrap();
    socket.set_reuseaddr(true).unwrap();
    socket.bind(addr).unwrap();
    socket.listen(1024).unwrap()
}

/// One process of a node: a listener that hands every connection to an acceptor. Stopping it
/// closes the listener and nothing else, so the sessions it accepted stay open, as a killed
/// process never closes them.
struct Endpoint {
    addr: SocketAddr,
    task: JoinHandle<()>,
    sessions: mpsc::Receiver<Session>,
    refused: Arc<AtomicUsize>,
}

impl Endpoint {
    fn start(listener: TcpListener, acceptor: Arc<Acceptor>) -> Endpoint {
        let addr = listener.local_addr().unwrap();
        let (tx, sessions) = mpsc::channel(8);
        let refused = Arc::new(AtomicUsize::new(0));
        let task = tokio::spawn({
            let refused = refused.clone();
            async move {
                while let Ok((tcp, _)) = listener.accept().await {
                    let (acceptor, tx, refused) = (acceptor.clone(), tx.clone(), refused.clone());
                    tokio::spawn(async move {
                        match acceptor.accept_tcp(tcp).await {
                            Ok(Accepted::Session(s)) => {
                                let _ = tx.send(s).await;
                            }
                            Ok(Accepted::Subflow(_)) => {}
                            Err(_) => {
                                refused.fetch_add(1, Ordering::SeqCst);
                            }
                        }
                    });
                }
            }
        });
        Endpoint {
            addr,
            task,
            sessions,
            refused,
        }
    }

    fn refused(&self) -> usize {
        self.refused.load(Ordering::SeqCst)
    }

    /// Whether this endpoint refused a transport within `limit`. The acceptor counts a refusal
    /// just after writing it, so the peer can see it a moment before the count rises.
    async fn has_refused_within(&self, limit: Duration) -> bool {
        let deadline = Instant::now() + limit;
        while self.refused() == 0 {
            if Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        true
    }

    async fn stop(self) {
        self.task.abort();
        let _ = self.task.await;
    }
}

/// A server key, its acceptor and a client that the acceptor admits.
struct Node {
    client: Identity,
    server: Identity,
    acceptor: Arc<Acceptor>,
}

fn node(config: Config) -> Node {
    let client = Identity::generate();
    let server = Identity::generate();
    let acceptor = Arc::new(Acceptor::new(
        server.clone(),
        PeerPolicy::allow(vec![client.node_id()]),
        config,
    ));
    Node {
        client,
        server,
        acceptor,
    }
}

/// A path manager session of `node.client` to `endpoint` through `proxy`, the responder's
/// side of it, and a stream that already carried a few bytes.
async fn joined(
    node: &Node,
    endpoint: &mut Endpoint,
    proxy: &Proxy,
    config: Config,
) -> (
    PathManager,
    Session,
    letify_link::Stream,
    letify_link::Stream,
) {
    let pm = PathManager::start(
        node.client.clone(),
        node.server.node_id(),
        vec![Candidate::tcp("direct", proxy.addr)],
        config,
        quick(),
    )
    .await
    .unwrap();
    let server_session = timeout(Duration::from_secs(5), endpoint.sessions.recv())
        .await
        .unwrap()
        .unwrap();
    let mut s = pm.session().open_stream().await.unwrap();
    s.write_all(b"before").await.unwrap();
    let mut sb = server_session.accept_stream().await.unwrap();
    let mut got = [0u8; 6];
    sb.read_exact(&mut got).await.unwrap();
    assert_eq!(&got, b"before");
    (pm, server_session, s, sb)
}

/// What a pending `accept_stream` returned within `limit`: `None` while it is still pending.
async fn failure_within(session: &Session, limit: Duration) -> Option<Error> {
    match timeout(limit, session.accept_stream()).await {
        Err(_) => None,
        Ok(Err(e)) => Some(e),
        Ok(Ok(_)) => panic!("the responder opened no stream"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_replaced_responder_fails_a_joined_session_within_a_second() {
    let node = node(hour());
    let mut first = Endpoint::start(listen_on(([127, 0, 0, 1], 0).into()), node.acceptor.clone());
    let proxy = Proxy::to(first.addr).await;
    let (pm, _old_session, mut s, _sb) = joined(&node, &mut first, &proxy, hour()).await;
    assert_eq!(pm.session().version(), PROTOCOL_VERSION);

    // The process dies: its listener goes, its sessions are never closed, and a new process
    // with the same key takes the same port. The proxy then drops the subflow as the kernel
    // of a killed process resets it.
    let addr = first.addr;
    first.stop().await;
    let fresh = Arc::new(Acceptor::new(
        node.server.clone(),
        PeerPolicy::allow(vec![node.client.node_id()]),
        hour(),
    ));
    let second = Endpoint::start(listen_on(addr), fresh);
    let started = Instant::now();
    proxy.drop_connections();

    let err = failure_within(pm.session(), Duration::from_secs(1))
        .await
        .expect("the session fails within a second, not after the resume window");
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(
        matches!(&err, Error::ConnectionLost(why) if why.contains("no longer has this session")),
        "{err}"
    );
    assert!(
        second.has_refused_within(Duration::from_secs(1)).await,
        "the new process refused the join"
    );
    assert!(pm.session().is_closed());
    assert!(matches!(
        pm.session().open_stream().await,
        Err(Error::ConnectionLost(_))
    ));
    let err = timeout(Duration::from_secs(1), async {
        loop {
            if let Err(e) = s.write_all(b"after").await {
                return e;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("a write on an open stream fails too");
    assert!(
        matches!(Error::from_io(&err), Some(Error::ConnectionLost(_))),
        "{err:?}"
    );
    second.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refusal_signed_by_another_key_is_ignored() {
    let node = node(hour());
    let mut first = Endpoint::start(listen_on(([127, 0, 0, 1], 0).into()), node.acceptor.clone());
    let proxy = Proxy::to(first.addr).await;
    let (pm, _server_session, mut s, mut sb) = joined(&node, &mut first, &proxy, hour()).await;

    // Whoever answers the port now holds another key. Its acceptor refuses the join, since
    // the join names an instance it is not, and signs the refusal with its own key.
    let addr = first.addr;
    first.stop().await;
    let forger = Arc::new(Acceptor::new(
        Identity::generate(),
        PeerPolicy::allow(vec![node.client.node_id()]),
        hour(),
    ));
    let forged = Endpoint::start(listen_on(addr), forger);
    proxy.drop_connections();

    assert!(
        failure_within(pm.session(), Duration::from_millis(1500))
            .await
            .is_none(),
        "a refusal that the peer did not sign must not end the session"
    );
    assert!(
        forged.has_refused_within(Duration::from_secs(1)).await,
        "the forger answered a join"
    );
    assert!(!pm.session().is_closed());

    // The real responder, which still holds the session, comes back and the session resumes.
    forged.stop().await;
    let back = Endpoint::start(listen_on(addr), node.acceptor.clone());
    s.write_all(b"after").await.unwrap();
    let mut got = [0u8; 5];
    timeout(Duration::from_secs(5), sb.read_exact(&mut got))
        .await
        .expect("the session resumes on its real responder")
        .unwrap();
    assert_eq!(&got, b"after");
    back.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_join_naming_another_instance_is_refused_at_once() {
    // The handshake timeout is the default 30 s: a refusal must not wait for it.
    let node = node(Config::default());
    let (mut rogue, srv) = duplex_pair();
    let mut bytes = b"LLNJ".to_vec();
    bytes.extend_from_slice(&[7u8; 64]);
    rogue.write_all(&bytes).await.unwrap();
    let accepted = timeout(Duration::from_secs(1), node.acceptor.accept(srv))
        .await
        .expect("the acceptor answers at once");
    assert!(matches!(accepted, Err(Error::Subflow(_))));
    let mut reply = [0u8; 68];
    timeout(Duration::from_secs(1), rogue.read_exact(&mut reply))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(&reply[..4], b"LLNU");
    // Then the acceptor closed the transport.
    let mut more = [0u8; 1];
    let n = timeout(Duration::from_secs(1), rogue.read(&mut more))
        .await
        .unwrap()
        .unwrap_or(0);
    assert_eq!(n, 0);
}

/// Carries an initiator's handshake from `client` to `server`, but holds back everything after
/// message 1 (the confirmation record and the records after it) until `release` is notified.
fn hold_confirmation(client: DuplexStream, server: DuplexStream, release: Arc<Notify>) {
    let (mut cr, mut cw) = tokio::io::split(client);
    let (mut sr, mut sw) = tokio::io::split(server);
    tokio::spawn(async move {
        let _ = tokio::io::copy(&mut sr, &mut cw).await;
    });
    tokio::spawn(async move {
        let mut head = vec![0u8; 10];
        if cr.read_exact(&mut head).await.is_err() {
            return;
        }
        let mut body = vec![0u8; u16::from_be_bytes([head[8], head[9]]) as usize];
        if cr.read_exact(&mut body).await.is_err() {
            return;
        }
        head.extend_from_slice(&body);
        if sw.write_all(&head).await.is_err() {
            return;
        }
        release.notified().await;
        let _ = tokio::io::copy(&mut cr, &mut sw).await;
    });
}

#[tokio::test(flavor = "multi_thread")]
async fn a_join_that_races_its_registration_waits_and_succeeds() {
    let node = node(Config::default());
    let release = Arc::new(Notify::new());
    let (ta, m_a) = duplex_pair();
    let (m_b, tb) = duplex_pair();
    hold_confirmation(m_a, m_b, release.clone());
    let first = tokio::spawn({
        let acceptor = node.acceptor.clone();
        async move { acceptor.accept(tb).await }
    });
    let a = Arc::new(
        Session::connect(ta, &node.client, node.server.node_id(), Config::default())
            .await
            .unwrap(),
    );
    assert_eq!(a.version(), PROTOCOL_VERSION);

    // The join reaches the acceptor while the session it names is not registered yet.
    let (ja, jb) = duplex_pair();
    let join = tokio::spawn({
        let acceptor = node.acceptor.clone();
        async move { acceptor.accept(jb).await }
    });
    let added = tokio::spawn({
        let a = a.clone();
        async move { a.add_subflow(ja).await }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!join.is_finished(), "a join of this instance waits");
    assert!(!added.is_finished());
    assert!(!a.is_closed());

    release.notify_one();
    let b = match timeout(Duration::from_secs(5), first)
        .await
        .unwrap()
        .unwrap()
    {
        Ok(Accepted::Session(b)) => b,
        _ => panic!("the handshake makes a session"),
    };
    let routed = timeout(Duration::from_secs(5), join)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(routed, Ok(Accepted::Subflow(id)) if id == b.session_id()));
    timeout(Duration::from_secs(5), added)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(a.subflow_count(), 2);
    assert_eq!(b.subflow_count(), 2);
}

/// A session of `client` to `acceptor` over an in-memory transport.
async fn pair(node: &Node, client_config: Config) -> (Session, Session) {
    let (ta, tb) = duplex_pair();
    let (connected, accepted) = tokio::join!(
        Session::connect(ta, &node.client, node.server.node_id(), client_config),
        node.acceptor.accept(tb)
    );
    match accepted {
        Ok(Accepted::Session(b)) => (connected.unwrap(), b),
        _ => panic!("the handshake makes a session"),
    }
}

/// The prefix a new subflow of `a` opens with, once it joined through `acceptor`.
async fn join_prefix(a: &Session, acceptor: &Acceptor) -> Vec<u8> {
    let (ta, m_a) = duplex_pair();
    let (m_b, tb) = duplex_pair();
    let mitm = Mitm::new(m_a, m_b, Prefix::Subflow);
    let (added, routed) = tokio::join!(a.add_subflow(ta), acceptor.accept(tb));
    added.unwrap();
    assert!(matches!(routed, Ok(Accepted::Subflow(_))));
    mitm.prefix.lock().unwrap().clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn two_default_nodes_speak_version_2_and_join_with_an_instance_tag() {
    assert_eq!(PROTOCOL_VERSION, 2);
    assert_eq!(Config::default().versions, 1..=2);
    let node = node(Config::default());
    let (a, b) = pair(&node, Config::default()).await;
    assert_eq!((a.version(), b.version()), (2, 2));
    let one = join_prefix(&a, &node.acceptor).await;
    let two = join_prefix(&a, &node.acceptor).await;
    assert_eq!(one.len(), 68);
    assert_eq!(&one[..4], b"LLNJ");
    assert_ne!(one[52..], two[52..], "the instance tag differs per join");
    assert_eq!(b.subflow_count(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_initiator_of_version_1_joins_a_default_responder_as_before() {
    let node = node(Config::default());
    let (a, b) = pair(&node, version_1(Config::default())).await;
    assert_eq!((a.version(), b.version()), (1, 1));
    let prefix = join_prefix(&a, &node.acceptor).await;
    assert_eq!(prefix.len(), 52);
    assert_eq!(&prefix[..4], b"LLNS");
    assert_eq!(b.subflow_count(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_responder_of_version_1_accepts_a_default_initiator_and_its_joins_as_before() {
    let node = node(version_1(Config::default()));
    let (a, b) = pair(&node, Config::default()).await;
    assert_eq!((a.version(), b.version()), (1, 1));
    let prefix = join_prefix(&a, &node.acceptor).await;
    assert_eq!(prefix.len(), 52);
    assert_eq!(&prefix[..4], b"LLNS");
    assert_eq!(b.subflow_count(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_replaced_responder_does_not_refuse_a_version_1_session() {
    let node = node(hour());
    let mut first = Endpoint::start(listen_on(([127, 0, 0, 1], 0).into()), node.acceptor.clone());
    let proxy = Proxy::to(first.addr).await;
    let (pm, _old_session, _s, _sb) = joined(&node, &mut first, &proxy, version_1(hour())).await;
    assert_eq!(pm.session().version(), 1);

    let addr = first.addr;
    first.stop().await;
    let fresh = Arc::new(Acceptor::new(
        node.server.clone(),
        PeerPolicy::allow(vec![node.client.node_id()]),
        hour(),
    ));
    let second = Endpoint::start(listen_on(addr), fresh);
    proxy.drop_connections();

    // A version 1 join names no instance, so the new process waits for a session as 3.0 did,
    // and the session keeps waiting for a path.
    assert!(
        failure_within(pm.session(), Duration::from_millis(1500))
            .await
            .is_none()
    );
    assert!(!pm.session().is_closed());
    second.stop().await;
}
