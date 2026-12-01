using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using StardewModdingAPI;

namespace JunimoKartRL
{
    /// <summary>一条来自 Python 的请求，以及把回复写回去的方法。</summary>
    internal sealed class Request
    {
        public int ClientId;          // 哪个 Python 连接发来的（= 哪个环境槽位）
        public JsonElement Body;
        public Action<string> Reply;
        public bool IsDisconnect;
    }

    /// <summary>
    /// 本地 TCP 服务器（只监听 127.0.0.1，外网连不进来）。
    /// 协议：每行一个 JSON（换行分隔）。Python 发请求，mod 回一行 JSON。
    ///
    /// 为什么要单独开线程：游戏主线程每帧只有十几毫秒，不能卡在“等网络”上。
    /// 网络线程只负责收发，把请求放进队列；真正操作游戏的事情都在主线程里做。
    ///
    /// 可以同时连多个 Python 客户端（并行训练）：每个连接一个线程、一个编号（ClientId），
    /// 所有请求进同一个队列，主线程按顺序处理。
    /// </summary>
    internal sealed class Server : IDisposable
    {
        private readonly int _port;
        private readonly IMonitor _monitor;
        private TcpListener _listener;
        private Thread _thread;
        private volatile bool _running;

        public readonly BlockingCollection<Request> Queue = new BlockingCollection<Request>();

        public Server(int port, IMonitor monitor)
        {
            _port = port;
            _monitor = monitor;
        }

        public void Start()
        {
            _listener = new TcpListener(IPAddress.Loopback, _port);
            _listener.Start();
            _running = true;
            _thread = new Thread(AcceptLoop) { IsBackground = true, Name = "JunimoKartRL-Server" };
            _thread.Start();
            _monitor.Log($"RL bridge listening on 127.0.0.1:{_port}", LogLevel.Info);
        }

        private int _nextId;

        private void AcceptLoop()
        {
            while (_running)
            {
                TcpClient client;
                try { client = _listener.AcceptTcpClient(); }
                catch { if (!_running) return; continue; }

                client.NoDelay = true;   // 关掉 Nagle 算法：小包立即发送，降低延迟
                int id = Interlocked.Increment(ref _nextId);
                var t = new Thread(() => ClientLoop(client, id)) { IsBackground = true, Name = $"JunimoKartRL-Client{id}" };
                t.Start();
            }
        }

        private void ClientLoop(TcpClient client, int id)
        {
            _monitor.Log($"Python client #{id} connected.", LogLevel.Info);
            try { HandleClient(client, id); }
            catch (Exception ex) { _monitor.Log($"Client #{id} error: {ex.Message}", LogLevel.Debug); }
            finally
            {
                client.Close();
                Queue.Add(new Request { ClientId = id, IsDisconnect = true });
                _monitor.Log($"Python client #{id} disconnected.", LogLevel.Info);
            }
        }

        private void HandleClient(TcpClient client, int id)
        {
            NetworkStream stream = client.GetStream();
            var reader = new StreamReader(stream, new UTF8Encoding(false));
            var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
            object writeLock = new object();

            string line;
            while (_running && (line = reader.ReadLine()) != null)
            {
                if (line.Length == 0) continue;
                JsonElement body;
                try { body = JsonDocument.Parse(line).RootElement.Clone(); }
                catch (Exception ex)
                {
                    lock (writeLock) writer.WriteLine(JsonSerializer.Serialize(new { ok = false, error = "bad json: " + ex.Message }));
                    continue;
                }
                Queue.Add(new Request
                {
                    ClientId = id,
                    Body = body,
                    Reply = s => { lock (writeLock) writer.WriteLine(s); }
                });
            }
        }

        public void Dispose()
        {
            _running = false;
            try { _listener?.Stop(); } catch { }
        }
    }
}
