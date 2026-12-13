export function insert(directory: Map<string, number>, user: string, id: number) {
    directory.set(user, id);
}
