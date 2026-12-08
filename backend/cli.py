#!/usr/bin/env python3
"""Manage users and roles (stored in MySQL; roles via Casbin).

    python cli.py add someone@gmail.com --role admin [--name "Full Name"]
    python cli.py set-role someone@gmail.com doctor
    python cli.py deactivate someone@gmail.com      # / activate
    python cli.py remove someone@gmail.com
    python cli.py list
    python cli.py roles
    python cli.py seed-dev                          # admin@example.com + doctor@example.com

In Docker: docker compose exec backend python cli.py <command>
"""
import argparse
import sys

import users_service
from db import SessionLocal, database_enabled, run_migrations
from permissions import permissions_of


def _user_or_exit(db, email: str):
    user = users_service.get_by_email(db, email)
    if user is None:
        sys.exit(f"User '{email}' not found.")
    return user


def cmd_add(db, args):
    user = users_service.create_user(db, args.email, args.role, args.name)
    print(f"Added '{user.email}' as {args.role}.")


def cmd_set_role(db, args):
    users_service.set_role(db, _user_or_exit(db, args.email), args.role)
    print(f"'{args.email}' is now {args.role}.")


def cmd_set_active(active: bool):
    def run(db, args):
        users_service.set_active(db, _user_or_exit(db, args.email), active)
        print(f"'{args.email}' {'activated' if active else 'deactivated'}.")
    return run


def cmd_remove(db, args):
    users_service.delete_user(db, _user_or_exit(db, args.email))
    print(f"Removed '{args.email}'.")


def cmd_list(db, args):
    users = users_service.list_users(db)
    if not users:
        print("No users.")
        return
    for u in users:
        status = "" if u.is_active else "  (inactive)"
        print(f"  {u.email:<40} {users_service.role_of(u.email) or '-':<10}{status}")


def cmd_roles(db, args):
    for role in users_service.available_roles():
        print(f"  {role:<10} {', '.join(permissions_of(role))}")


def cmd_seed_dev(db, args):
    created = users_service.seed_dev_users(db)
    print(f"Created: {created}" if created else "Sample users already exist.")


def main():
    parser = argparse.ArgumentParser(description="Manage users and roles for Depression Detector.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("add", help="Create a user")
    p.add_argument("email")
    p.add_argument("--role", required=True)
    p.add_argument("--name", default="")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("set-role", help="Change a user's role")
    p.add_argument("email")
    p.add_argument("role")
    p.set_defaults(func=cmd_set_role)

    for name, active in (("activate", True), ("deactivate", False)):
        p = sub.add_parser(name, help=f"{name.capitalize()} a user")
        p.add_argument("email")
        p.set_defaults(func=cmd_set_active(active))

    p = sub.add_parser("remove", help="Delete a user")
    p.add_argument("email")
    p.set_defaults(func=cmd_remove)

    sub.add_parser("list", help="List users").set_defaults(func=cmd_list)
    sub.add_parser("roles", help="List roles and their permissions").set_defaults(func=cmd_roles)
    sub.add_parser("seed-dev", help="Create the sample admin/doctor users").set_defaults(func=cmd_seed_dev)

    args = parser.parse_args()
    if not database_enabled():
        sys.exit("Database not configured: set MYSQL_HOST (see backend/.env*).")
    run_migrations()
    with SessionLocal() as db:
        try:
            args.func(db, args)
        except users_service.UserError as e:
            sys.exit(str(e))


if __name__ == "__main__":
    main()
