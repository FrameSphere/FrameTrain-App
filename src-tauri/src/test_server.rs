// test_server.rs – kleiner HTTP-Server fuer Tests: beantwortet Anfragen der
// Reihe nach mit vorgegebenen Antworten und merkt sich, was ankam.
// Ist die Liste leer, antwortet er mit {"status":"pending"}.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

type Answer = (u16, String, Option<u64>);

pub struct MockServer {
    pub base: String,
    server: Arc<tiny_http::Server>,
    answers: Arc<Mutex<VecDeque<Answer>>>,
    seen: Arc<Mutex<Vec<serde_json::Value>>>,
}

impl MockServer {
    /// Antworten: (Status, Text, Retry-After)
    pub fn start(answers: Vec<(u16, &str, Option<u64>)>) -> Self {
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
        let base = format!("http://{}", server.server_addr().to_ip().unwrap());
        let answers: VecDeque<Answer> = answers.into_iter().map(|(s, b, r)| (s, b.to_string(), r)).collect();
        let answers = Arc::new(Mutex::new(answers));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (srv, a, r) = (server.clone(), answers.clone(), seen.clone());
        std::thread::spawn(move || {
            while let Ok(mut req) = srv.recv() {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                r.lock().unwrap().push(serde_json::from_str(&body).unwrap_or(serde_json::Value::Null));
                let (status, text, retry) = a.lock().unwrap().pop_front()
                    .unwrap_or((200, r#"{"status":"pending"}"#.into(), None));
                let mut resp = tiny_http::Response::from_string(text).with_status_code(status);
                if let Some(s) = retry {
                    resp.add_header(tiny_http::Header::from_bytes("Retry-After", s.to_string()).unwrap());
                }
                let _ = req.respond(resp);
            }
        });
        Self { base, server, answers, seen }
    }

    pub fn push(&self, status: u16, text: &str) {
        self.answers.lock().unwrap().push_back((status, text.to_string(), None));
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    pub fn requests(&self) -> Vec<serde_json::Value> {
        self.seen.lock().unwrap().clone()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.server.unblock();
    }
}

/// Adresse, an der niemand lauscht (kein Netz).
pub fn closed_port() -> String {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    format!("http://127.0.0.1:{}/x", port)
}
