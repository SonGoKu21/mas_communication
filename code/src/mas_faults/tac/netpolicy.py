"""Install network policy from a trusted helper, never inside agent commands."""
from __future__ import annotations
import ipaddress
import json
import subprocess
import sys
import re
from .contracts import TACError


def host_forward_rule(bridge: str, subnet: str, run_id: str) -> list[str]:
    if not re.fullmatch(r"br-[a-f0-9]{12}",bridge) or not re.fullmatch(r"mas-tac-[a-f0-9]{12}",run_id):
        raise TACError("forward rule must name this run's private Docker bridge")
    network=ipaddress.ip_network(subnet)
    if network.version!=4 or not network.is_private or not 16 <= network.prefixlen <= 30:
        raise TACError("forward rule requires a bounded private subnet")
    return ["-i",bridge,"-o",bridge,"-s",str(network),"-d",str(network),
            "-m","comment","--comment",run_id,"-j","ACCEPT"]


def policy_commands(gateway_ip: str, ports: list[int], *, inbound_ports: list[int] | None = None,
                    peer_subnet: str | None = None) -> list[list[str]]:
    try:
        address = ipaddress.ip_address(gateway_ip)
    except ValueError as error:
        raise TACError("invalid gateway IP") from error
    if address.version != 4 or address.is_loopback or address.is_unspecified:
        raise TACError("gateway must be a concrete IPv4 address")
    incoming = inbound_ports or []
    if any(type(port) is not int or not 1 <= port <= 65535 for port in ports+incoming):
        raise TACError("invalid gateway port")
    if incoming and (peer_subnet is None or ipaddress.ip_network(peer_subnet).version != 4):
        raise TACError("gateway listeners need an explicit private peer subnet")
    commands = []
    for binary in ("iptables", "ip6tables"):
        for chain in ("INPUT", "OUTPUT", "FORWARD"):
            commands += [[binary,"-P",chain,"DROP"],[binary,"-F",chain]]
        commands += [[binary,"-A","INPUT","-m","conntrack","--ctstate","ESTABLISHED,RELATED","-j","ACCEPT"],
                     [binary,"-A","OUTPUT","-m","conntrack","--ctstate","ESTABLISHED,RELATED","-j","ACCEPT"],
                     [binary,"-A","INPUT","-i","lo","-j","ACCEPT"],
                     [binary,"-A","OUTPUT","-o","lo","-j","ACCEPT"]]
    for port in sorted(set(ports)):
        commands.append(["iptables","-A","OUTPUT","-d",gateway_ip,"-p","tcp","--dport",str(port),"-j","ACCEPT"])
    for port in sorted(set(incoming)):
        commands.append(["iptables","-A","INPUT","-s",peer_subnet,"-p","tcp","--dport",str(port),"-j","ACCEPT"])
    if incoming:
        commands.append(["iptables","-A","INPUT","-s",peer_subnet,"-p","icmp","-j","ACCEPT"])
    # The official init script discovers the preconfigured service host by ping.
    commands.append(["iptables","-A","OUTPUT","-d",gateway_ip,"-p","icmp","-j","ACCEPT"])
    return commands


def main() -> None:
    configuration = json.load(sys.stdin)
    for command in policy_commands(configuration["gateway_ip"], configuration["ports"],
                                   inbound_ports=configuration.get("inbound_ports"),peer_subnet=configuration.get("peer_subnet")):
        subprocess.run(command, check=True, timeout=15)


if __name__ == "__main__":
    main()
