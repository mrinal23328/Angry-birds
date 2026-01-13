
import dns.resolver

# Set the domain to verify and the expected poisoned IP
target_domain = "example.com"
expected_ip = "10.0.0.1"

# Set the DNS server to query
dns_server = "127.0.0.1"

# Create a DNS resolver
resolver = dns.resolver.Resolver()
resolver.nameservers = [dns_server]

try:
    # Query the DNS server for the A record of the target domain
    answers = resolver.resolve(target_domain, "A")
    for answer in answers:
        if str(answer) == expected_ip:
            print(f"DNS cache poisoning successful! {target_domain} resolved to {answer}")
        else:
            print(f"DNS cache poisoning failed. {target_domain} resolved to {answer}")
except dns.resolver.NoAnswer:
    print(f"DNS cache poisoning failed. No A record found for {target_domain}")
except dns.resolver.NXDOMAIN:
    print(f"DNS cache poisoning failed. {target_domain} does not exist.")
except Exception as e:
    print(f"An error occurred: {e}")
