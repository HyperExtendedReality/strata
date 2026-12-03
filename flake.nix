{
  description = "Strata reproducible Linux / xwin cross-build devShell";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          rustc
          cargo
          rustfmt
          clippy
          vulkan-headers
          vulkan-loader
          vulkan-tools
          spirv-tools
          shader-slang
          cargo-xwin
          lld
          pkg-config
        ];
      };
    };
}
