// Local Next.js build and server only. Reject outbound connections before DNS.
const net = require("node:net");
const connect = net.Socket.prototype.connect;
net.Socket.prototype.connect = function (...args) {
  const [options] = net._normalizeArgs(args);
  const host = options.host || "localhost";
  if (!options.path && !["localhost", "127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(host)) {
    throw new Error("Neo3D allows loopback sockets only");
  }
  return connect.apply(this, args);
};
