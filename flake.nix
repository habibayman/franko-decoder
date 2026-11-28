{
  description = "Franco dev env";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/0bb2eedc20e4739f29e8045034f2828ad7054f8f";
    flake-parts.url = "github:hercules-ci/flake-parts";
  };

  # IMPORTANT NOTE:
  # to run pytorch on gpu, its required to install cuda in nix-ld
  # or use fhs-env instead of this

  outputs =
    inputs@{ flake-parts, nixpkgs, ... }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      perSystem = { pkgs, system, ... }: {
        _module.args.pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };

        devShells.default = pkgs.mkShell {
          name = "nlp";
          nativeBuildInputs = with pkgs; [
            uv
            graphviz
          ];

          env = {
            QT_QPA_PLATFORM = "wayland";
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
              "/run/opengl-driver"
              pkgs.stdenv.cc.cc

              # gui libs for pyqt
              pkgs.libGL
              pkgs.libxkbcommon
              pkgs.fontconfig
              pkgs.freetype
              pkgs.glib
              pkgs.dbus
              pkgs.wayland
              pkgs.libx11 # required by PyQt6's precompiled libQt6Gui.so.6
            ];
            SSL_CERT_FILE = "/etc/ssl/certs/ca-certificates.crt";
          };
        };
      };
    };
}
