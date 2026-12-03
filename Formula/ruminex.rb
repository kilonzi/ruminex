class Ruminex < Formula
  desc "Local-first, Rust-backed agentic memory & hybrid retrieval engine"
  homepage "https://github.com/kilonzi/ruminex"
  license "Apache-2.0"
  version "0.1.0"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/kilonzi/ruminex/releases/download/v0.1.0/ruminex-macos-arm64.tar.gz"
    else
      url "https://github.com/kilonzi/ruminex/releases/download/v0.1.0/ruminex-macos-x86_64.tar.gz"
    end
  end

  on_linux do
    url "https://github.com/kilonzi/ruminex/releases/download/v0.1.0/ruminex-linux-x86_64.tar.gz"
  end

  def install
    bin.install "ruminex"
  end

  test do
    assert_match "ruminex", shell_output("#{bin}/ruminex --help")
  end
end
