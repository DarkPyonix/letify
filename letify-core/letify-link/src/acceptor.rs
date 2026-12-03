//! The listener side of a node: it reads what a new transport starts with and routes it. A
//! resuming subflow goes to the live session that its preamble names, a new handshake becomes a
//! new session that is returned to the caller. It owns the table of live sessions and nothing
//! about accepting sockets: the caller hands it transports one at a time.

use std::collections::HashMap;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use tokio::sync::Notify;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::TcpStream;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::handshake::{self, Instance};
use crate::identity::{Identity, NodeId, PeerPolicy};
use crate::keys;
use crate::session::{
    JOIN_PREFIX, JOIN_PREFIX_TAGGED, Session, SessionId, Transport, UNKNOWN_MAGIC, WeakSession,
};

/// Joins of one session that may be in progress at the same time.
const MAX_PENDING_JOINS: usize = 8;

/// What an incoming transport turned out to be.
pub enum Accepted {
    /// A new handshake completed. The caller owns the session.
    Session(Session),
    /// A subflow of the live session with this id. It was added to that session.
    Subflow(SessionId),
}

/// Routes incoming transports to sessions.
pub struct Acceptor {
    identity: Identity,
    policy: PeerPolicy,
    config: Config,
    sessions: Mutex<HashMap<SessionId, Entry>>,
    /// Woken when a session enters the table, for joins that arrived before it.
    registered: Notify,
    half_open: Arc<AtomicUsize>,
    /// The random id of this acceptor's table of sessions. A process that starts again has a
    /// new one, so a join that names another refers to a session this acceptor never had. SPEC.md
    /// letify-link, Session items 1 and 5.
    instance: Instance,
}

/// A live session of the table and the joins in progress for it.
struct Entry {
    session: WeakSession,
    pending: Arc<AtomicUsize>,
}

/// One slot of a counter, given back when dropped.
struct Slot(Arc<AtomicUsize>);

impl Slot {
    /// Take a slot unless `limit` are taken.
    fn take(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Slot> {
        let taken = counter.fetch_add(1, Ordering::SeqCst);
        if taken >= limit {
            counter.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(Slot(counter.clone()))
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Gives back the bytes the acceptor already read, then reads from the transport.
struct Prefixed<T> {
    prefix: Vec<u8>,
    pos: usize,
    inner: T,
}

impl<T: AsyncRead + Unpin> AsyncRead for Prefixed<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.pos < self.prefix.len() {
            let n = (self.prefix.len() - self.pos).min(buf.remaining());
            let start = self.pos;
            buf.put_slice(&self.prefix[start..start + n]);
            self.pos += n;
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<T: AsyncWrite + Unpin> AsyncWrite for Prefixed<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        b: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, b)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

impl Acceptor {
    /// An acceptor for the node `identity`. `policy` decides which initiators may start a
    /// session; `config` applies to every session it creates.
    pub fn new(identity: Identity, policy: PeerPolicy, config: Config) -> Self {
        Acceptor {
            identity,
            policy,
            config,
            sessions: Mutex::new(HashMap::new()),
            registered: Notify::new(),
            half_open: Arc::new(AtomicUsize::new(0)),
            instance: handshake::new_instance(),
        }
    }

    /// Refuse `node` from now on and close every live session this acceptor created to it,
    /// with the reason `revoked`. A handshake from it fails with `Error::UnknownPeer`, and so
    /// does a subflow that tries to resume one of its sessions. SPEC.md letify-link, Session
    /// item 9.
    pub fn revoke(&self, node: NodeId) {
        self.policy.revoke(node);
        let sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        for session in sessions.values().filter_map(|e| e.session.upgrade()) {
            if session.peer().canonical() == node.canonical() {
                session.begin_close(Some("revoked"));
            }
        }
    }

    /// Accept `node` again after [`Acceptor::revoke`], subject to the policy as before. A
    /// session that was closed stays closed.
    pub fn reinstate(&self, node: NodeId) {
        self.policy.reinstate(node);
    }

    /// Tune an accepted TCP stream as [`crate::tcp::tune`] does, then accept it.
    pub async fn accept_tcp(&self, stream: TcpStream) -> Result<Accepted> {
        crate::tcp::tune(&stream)?;
        self.accept(stream).await
    }

    /// Read the start of `transport` and route it. A subflow that names no live session is
    /// dropped (the transport is closed) and reported as `Error::Subflow`. A version 2 subflow
    /// that names a session of another instance of this node is first answered with a refusal
    /// signed by the node key, so its peer fails that session at once.
    pub async fn accept<T: Transport>(&self, mut transport: T) -> Result<Accepted> {
        let _slot = Slot::take(&self.half_open, self.config.max_half_open)
            .ok_or_else(|| Error::Handshake("too many handshakes in progress".into()))?;
        let mut magic = [0u8; 4];
        tokio::time::timeout(
            self.config.handshake_timeout,
            transport.read_exact(&mut magic),
        )
        .await
        .map_err(|_| Error::Handshake("timed out waiting for the first bytes".into()))?
        .map_err(|e| Error::Handshake(format!("the transport closed at once: {e}")))?;
        match &magic {
            b"LLNK" => {
                let gauge = crate::session::gauge_of(&transport);
                let prefixed = Prefixed {
                    prefix: magic.to_vec(),
                    pos: 0,
                    inner: transport,
                };
                let session = Session::accept_gauged(
                    prefixed,
                    &self.identity,
                    self.policy.clone(),
                    self.config.clone(),
                    gauge,
                    self.instance,
                )
                .await?;
                let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
                sessions.retain(|_, e| e.session.upgrade().is_some());
                sessions.insert(
                    session.session_id(),
                    Entry {
                        session: session.downgrade(),
                        pending: Arc::new(AtomicUsize::new(0)),
                    },
                );
                drop(sessions);
                self.registered.notify_waiters();
                Ok(Accepted::Session(session))
            }
            b"LLNS" | b"LLNJ" => {
                // `LLNJ` is the join of a session of version 2 or later: the prefix carries an
                // instance tag after the challenge.
                let tagged = magic == *b"LLNJ";
                let len = if tagged {
                    JOIN_PREFIX_TAGGED
                } else {
                    JOIN_PREFIX
                };
                let mut rest = vec![0u8; len - 4];
                tokio::time::timeout(
                    self.config.handshake_timeout,
                    transport.read_exact(&mut rest),
                )
                .await
                .map_err(|_| Error::Subflow("timed out reading the join prefix".into()))?
                .map_err(|e| Error::Subflow(format!("the transport closed: {e}")))?;
                let token: [u8; 32] = rest[..32].try_into().unwrap();
                let challenge: [u8; 16] = rest[32..48].try_into().unwrap();
                if tagged && !keys::instance_tag_is_valid(&self.instance, &token, &rest[48..]) {
                    // The join names a session of another instance of this node, which this
                    // acceptor can never have: no wait could find it.
                    self.refuse_unknown(&mut transport, &rest).await;
                    return Err(Error::Subflow(
                        "the join names a session of another instance of this node".into(),
                    ));
                }
                // The token names no session to anyone without its secret, so each live
                // session is asked whether the token is its own. A join can arrive before the
                // session it names is registered, when its path is faster than the path that
                // started the session, so it waits for the table to change, up to the
                // handshake timeout. A version 2 join waits only when it names this instance.
                let deadline = tokio::time::Instant::now() + self.config.handshake_timeout;
                let (session, pending) = loop {
                    let woken = self.registered.notified();
                    tokio::pin!(woken);
                    woken.as_mut().enable();
                    let found = {
                        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
                        sessions.retain(|_, e| e.session.upgrade().is_some());
                        sessions
                            .values()
                            .filter_map(|e| Some((e.session.upgrade()?, e.pending.clone())))
                            .find(|(s, _)| s.owns_token(&token))
                    };
                    if let Some(found) = found {
                        break found;
                    }
                    if tokio::time::timeout_at(deadline, woken).await.is_err() {
                        return Err(Error::Subflow("no live session owns this token".into()));
                    }
                };
                if !self.policy.accepts(&session.peer()) {
                    return Err(Error::UnknownPeer(session.peer()));
                }
                let _join = Slot::take(&pending, MAX_PENDING_JOINS)
                    .ok_or_else(|| Error::Subflow("too many joins in progress".into()))?;
                session.add_subflow_routed(transport, challenge).await?;
                Ok(Accepted::Subflow(session.session_id()))
            }
            _ => Err(Error::Handshake(
                "the transport does not start with the letify-link magic".into(),
            )),
        }
    }

    /// Answer a version 2 join whose prefix after the magic is `join` (token, challenge and
    /// instance tag) with the unknown session refusal: `LLNU` and the node key's signature over
    /// that prefix. The transport closes when the caller drops it. SPEC.md letify-link, Session
    /// item 5.
    async fn refuse_unknown<T: Transport>(&self, transport: &mut T, join: &[u8]) {
        let mut reply = UNKNOWN_MAGIC.to_vec();
        reply.extend_from_slice(&self.identity.sign(&keys::unknown_session_message(join)));
        let _ = tokio::time::timeout(self.config.handshake_timeout, async {
            transport.write_all(&reply).await?;
            transport.flush().await?;
            transport.shutdown().await
        })
        .await;
    }
}
