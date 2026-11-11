# Serve a built Jekyll site with read-only access to its public visitor totals.
require "net/http"
require "webrick"

root = File.realpath(ARGV.fetch(0))
abort "Expected a built site at #{root}" unless File.file?(File.join(root, "index.html"))
summary = URI("https://cosmicrealm-visitor-stats.pages.dev/v1/summary")
mime = WEBrick::HTTPUtils::DefaultMimeTypes.merge("mjs" => "text/javascript", "wasm" => "application/wasm")
server = WEBrick::HTTPServer.new(
  Port: 4000, DocumentRoot: root, MimeTypes: mime, DirectoryIndex: ["index.html"], AccessLog: []
)
server.mount_proc("/v1/summary") do |request, response|
  response["Cache-Control"] = "no-store"
  unless request.path == "/v1/summary" && request.request_method == "GET"
    response["Allow"] = "GET"
    response.status = 405
    next
  end
  begin
    upstream = Net::HTTP.start(summary.host, summary.port, use_ssl: true, open_timeout: 4, read_timeout: 6) do |http|
      http.get(summary.request_uri, "Accept" => "application/json")
    end
    response.status = upstream.code.to_i
    response["Content-Type"] = "application/json"
    response.body = upstream.body
  rescue IOError, SystemCallError, SocketError, Timeout::Error, OpenSSL::SSL::SSLError
    response.status = 503
  end
end
%w[INT TERM].each { |signal| trap(signal) { server.shutdown } }
server.start
