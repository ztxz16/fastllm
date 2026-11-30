#include "shared.h"
#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <chrono>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>

namespace serving {
namespace net = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
using tcp = net::ip::tcp;
using Ec = boost::system::error_code;
namespace {
// Workers may complete after the accept loop begins its shutdown.
struct Dispatch {
    std::mutex mutex;
    bool open = true;
};
class Session : public std::enable_shared_from_this<Session> {
    tcp::socket socket;
    net::steady_timer deadline, heartbeat;
    using Clock = std::chrono::steady_clock;
    Clock::time_point lastChunk;
    static constexpr auto heartbeatInterval = std::chrono::seconds(15);
    beast::flat_buffer input;
    std::unique_ptr<http::request_parser<http::string_body>> parser;
    const Options &opt;
    Handler &handle;
    std::shared_ptr<Dispatch> dispatch;
    ClientPtr client;
    bool keep = false, streaming = false, ending = false;
    std::deque<std::shared_ptr<std::string>> writes;
    std::atomic<size_t> pending{0};
    static constexpr size_t limit = 4 * 1024 * 1024;

    void close() {
        if (client)
            client->cancelled = true;
        Ec ec;
        deadline.cancel();
        heartbeat.cancel();
        socket.close(ec);
    }
    void timeout(int seconds) {
        deadline.expires_after(std::chrono::seconds(seconds));
        deadline.async_wait([self = shared_from_this()](Ec ec) {
            if (!ec)
                self->close();
        });
    }
    void scheduleHeartbeat() {
        heartbeat.expires_at(lastChunk + heartbeatInterval);
        heartbeat.async_wait([self = shared_from_this(), owner = client](Ec ec) {
            if (ec || self->client != owner || owner->cancelled || self->ending)
                return;
            if (Clock::now() >= self->lastChunk + heartbeatInterval) {
                if (self->writes.empty())
                    owner->send({200, ": keep-alive\n\n", true, false});
                self->lastChunk = Clock::now();
            }
            self->scheduleHeartbeat();
        });
    }
    void write() {
        auto data = writes.front();
        net::async_write(socket, net::buffer(*data), [self = shared_from_this(), data](Ec ec, size_t n) {
            if (ec) {
                self->close();
                return;
            }
            self->pending.fetch_sub(n);
            self->writes.pop_front();
            if (!self->writes.empty())
                self->write();
            else if (self->ending) {
                if (!self->keep)
                    self->close();
                else
                    self->read();
            }
        });
    }
    void output(Reply reply, size_t reserved, const ClientPtr &owner) {
        if (!socket.is_open() || owner != client || ending) {
            pending.fetch_sub(reserved);
            return;
        }
        std::ostringstream out;
        if (!streaming) {
            auto status = http::status(reply.status);
            out << "HTTP/1.1 " << reply.status << " " << http::obsolete_reason(status) << "\r\n"
                << "Connection: " << (keep ? "keep-alive" : "close") << "\r\nCache-Control: no-cache\r\n";
            if (reply.stream)
                out << "Content-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            else
                out << "Content-Type: application/json\r\nContent-Length: " << reply.data.size()
                    << "\r\n\r\n";
            streaming = reply.stream;
            if (streaming && opt.role != "gateway") {
                lastChunk = Clock::now();
                scheduleHeartbeat();
            }
        }
        if (streaming) {
            if (!reply.data.empty()) {
                lastChunk = Clock::now();
                out << std::hex << reply.data.size() << "\r\n" << reply.data << "\r\n";
            }
            if (reply.final)
                heartbeat.cancel();
            if (reply.final)
                out << "0\r\n\r\n";
        } else
            out << reply.data;
        ending = reply.final;
        auto data = std::make_shared<std::string>(out.str());
        pending.fetch_sub(reserved - data->size());
        if (data->empty())
            return;
        writes.push_back(data);
        if (writes.size() == 1)
            write();
    }
    void received() {
        auto req = parser->release();
        keep = req.keep_alive();
        client = std::make_shared<Client>();
        std::weak_ptr<Session> weak = shared_from_this();
        std::weak_ptr<Client> request = client;
        client->send = [weak, request, gate = dispatch](Reply r) {
            std::lock_guard<std::mutex> lock(gate->mutex);
            if (!gate->open)
                return;
            auto self = weak.lock();
            auto owner = request.lock();
            if (!self || !owner || owner->cancelled)
                return;
            size_t cost = r.data.size() + 512;
            if (self->pending.fetch_add(cost) + cost > limit && (r.stream || !r.final)) {
                self->pending.fetch_sub(cost);
                if (!owner->cancelled.exchange(true))
                    net::post(self->socket.get_executor(), [self, owner] {
                        if (self->client == owner)
                            self->close();
                    });
                return;
            }
            net::post(self->socket.get_executor(), [self, owner, cost, r = std::move(r)]() mutable {
                self->output(std::move(r), cost, owner);
            });
        };
        client->session = std::string(req["x-session-id"]);
        if (client->session.empty())
            client->session = std::string(req["x-smg-routing-key"]);
        client->authorization = std::string(req[http::field::authorization]);
        client->apiKey = std::string(req["x-api-key"]);
        std::string path(req.target());
        if (auto pos = path.find('?'); pos != std::string::npos)
            path.resize(pos);
        timeout(opt.requestTimeoutSeconds);
        socket.async_wait(tcp::socket::wait_read, [self = shared_from_this(), owner = client](Ec err) {
            if (err || owner != self->client || !self->socket.is_open())
                return;
            char c;
            Ec pe;
            if (!self->socket.receive(net::buffer(&c, 1), tcp::socket::message_peek, pe) &&
                pe != net::error::would_block)
                self->close();
        });
        if (!opt.key.empty() && path.rfind("/v1", 0) == 0 && client->authorization != "Bearer " + opt.key &&
            client->apiKey != opt.key)
            client->send(requestError(path, 401, "Unauthorized"));
        else
            handle(std::string(req.method_string()), std::move(path), std::move(req.body()), client);
    }

  public:
    Session(tcp::socket sock, const Options &o, Handler &h, std::shared_ptr<Dispatch> d)
        : socket(std::move(sock)), deadline(socket.get_executor()), heartbeat(socket.get_executor()), opt(o), handle(h),
          dispatch(std::move(d)) {}
    void shutdown() {
        close();
    }
    void read() {
        Ec ignored;
        if (client) {
            client->cancelled = true;
            client.reset();
            socket.cancel(ignored);
        }
        streaming = ending = false;
        parser = std::make_unique<http::request_parser<http::string_body>>();
        parser->body_limit(24 * 1024 * 1024);
        timeout(45);
        http::async_read(socket, input, *parser, [self = shared_from_this()](Ec ec, size_t) {
            if (ec) {
                if (ec != http::error::end_of_stream &&
                    ec.category() == http::make_error_code(http::error::bad_method).category()) {
                    const auto status = ec == http::error::body_limit ? http::status::payload_too_large
                                        : ec == http::error::header_limit
                                            ? http::status::request_header_fields_too_large
                                            : http::status::bad_request;
                    auto rejection = std::make_shared<http::response<http::string_body>>(status, 11);
                    rejection->set(http::field::content_type, "application/json");
                    rejection->keep_alive(false);
                    rejection->body() = Json({{"error", std::string(rejection->reason())}}).dump();
                    rejection->prepare_payload();
                    http::async_write(self->socket, *rejection,
                                      [self, rejection](Ec, size_t) { self->close(); });
                } else
                    self->close();
                return;
            }
            self->received();
        });
    }
};
} // namespace
void listen(const Options &opt, Handler handler) {
    net::io_context loop(1);
    tcp::acceptor acceptor(loop);
    tcp::endpoint endpoint(net::ip::make_address(opt.host), opt.port);
    acceptor.open(endpoint.protocol());
    acceptor.set_option(tcp::acceptor::reuse_address(true));
    acceptor.bind(endpoint);
    acceptor.listen();
    auto dispatch = std::make_shared<Dispatch>();
    std::vector<std::weak_ptr<Session>> sessions;
    size_t accepted = 0;
    std::function<void()> accept;
    accept = [&] {
        acceptor.async_accept([&](Ec ec, tcp::socket socket) {
            if (!ec) {
                socket.set_option(tcp::no_delay(true), ec);
                socket.non_blocking(true, ec);
                auto session = std::make_shared<Session>(std::move(socket), opt, handler, dispatch);
                if (++accepted % 256 == 0)
                    sessions.erase(std::remove_if(sessions.begin(), sessions.end(),
                                                  [](const auto &w) { return w.expired(); }),
                                   sessions.end());
                sessions.push_back(session);
                session->read();
            }
            if (acceptor.is_open())
                accept();
        });
    };
    net::signal_set signals(loop, SIGTERM, SIGINT);
    signals.async_wait([&](Ec, int) {
        {
            std::lock_guard<std::mutex> lock(dispatch->mutex);
            dispatch->open = false;
        }
        acceptor.close();
        for (auto &w : sessions)
            if (auto session = w.lock())
                session->shutdown();
    });
    accept();
    std::cerr << "Ready on " << opt.host << ":" << opt.port << " (" << opt.role << ")\n";
    loop.run();
}
} // namespace serving
