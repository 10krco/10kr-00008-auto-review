export function lookup(directory: Map<string, number>, user: string) {
    return directory.get(user.toLowerCase());
}
